import numpy as np
import pytest

from src.analysis.four_stream_block_ridge import block_predictions, select_blocks
from src.inference.hb_forecast_mean import mean_predictions


RIDGES = [0.001, 0.1, 1.0, 10.0]


def fixture():
    rng = np.random.default_rng(601)
    n = 48
    people = np.repeat([f"person_{i:02d}" for i in range(12)], 4)
    hb = rng.normal(size=(n, 2, 5, 2)).astype(np.float32)
    conditions = np.eye(3)[rng.integers(0, 3, size=n)]
    y = hb[:, :, 1:3].astype(float) + conditions[:, 0, None, None, None]
    y += rng.normal(size=y.shape, scale=0.25)
    return hb, conditions, y.astype(np.float32), people, rng.permutation(40), rng.permutation(np.arange(40, 48))


def test_mean_predictions_match_old_hb_block_and_keep_row_order():
    h, c, y, people, fit, held = fixture()
    oof, prediction, audit = mean_predictions(h, c, y, people, fit, held, RIDGES)
    ye = y.reshape(len(y), -1).astype(float)
    e = np.ones((len(y), 3))
    (_, ridge), risks = select_blocks(h, e, c, ye, people, fit, held, [0.0], RIDGES, 3)
    _, expected = next(block_predictions(h, e, c, ye, fit, held, [0.0], [ridge]))
    np.testing.assert_array_equal(prediction, expected.reshape(y[held].shape))
    assert audit["final"]["ridge"] == ridge
    assert audit["final"]["cv_person_nmse"] == [risks[(0.0, value)] for value in RIDGES]
    assert audit["final"]["fit_rows"] == fit.tolist()
    assert audit["final"]["predict_rows"] == held.tolist()
    for row in audit["oof"]:
        positions = np.flatnonzero(np.isin(fit, row["predict_rows"]))
        assert np.array_equal(fit[positions], row["predict_rows"])
        _, expected = next(block_predictions(
            h, e, c, ye, row["fit_rows"], row["predict_rows"], [0.0], [row["ridge"]]
        ))
        np.testing.assert_array_equal(oof[positions], expected.reshape(y[fit[positions]].shape))


def test_mean_predictions_isolate_outer_and_inner_held_outcomes():
    h, c, y, people, fit, held = fixture()
    oof, prediction, audit = mean_predictions(h, c, y, people, fit, held, RIDGES)
    no_held_target = y.copy()
    no_held_target[held] = np.nan
    repeat_oof, repeat_prediction, repeat_audit = mean_predictions(h, c, no_held_target, people, fit, held, RIDGES)
    np.testing.assert_array_equal(repeat_oof, oof)
    np.testing.assert_array_equal(repeat_prediction, prediction)
    assert repeat_audit == audit

    outer_fold = audit["oof"][0]
    # A change that could alter the full-train ridge leaves this fold's own fit and ridge untouched.
    altered = no_held_target.copy()
    altered[outer_fold["predict_rows"]] *= 1_000
    repeat_oof, _, repeat_audit = mean_predictions(h, c, altered, people, fit, held, RIDGES)
    positions = np.isin(fit, outer_fold["predict_rows"])
    np.testing.assert_array_equal(repeat_oof[positions], oof[positions])
    assert repeat_audit["oof"][0] == outer_fold
    for fold in audit["oof"] + [audit["final"]]:
        assert set(fold["fit_people"]).isdisjoint(fold["predict_people"])
        for subfold in fold["tuning"]:
            assert set(subfold["fit_people"]).isdisjoint(subfold["predict_people"])
            assert set(subfold["fit_people"] + subfold["predict_people"]) == set(fold["fit_people"])


def test_mean_predictions_smallest_nested_fit_and_overlap_rejection():
    h, c, y, people, _, held = fixture()
    fit = np.arange(12)
    oof, prediction, audit = mean_predictions(h, c, y, people, fit, held, RIDGES)
    assert oof.shape == y[fit].shape and prediction.shape == y[held].shape
    assert all(len(fold["tuning"]) == 2 for fold in audit["oof"])
    with pytest.raises(ValueError, match="disjoint"):
        mean_predictions(h, c, y, people, fit[:-1], [fit[-1]], RIDGES)
