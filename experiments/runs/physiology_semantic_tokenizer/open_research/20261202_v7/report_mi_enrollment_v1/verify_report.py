"""Reconstruct retained Shin predictions and aggregates without loading measurements or fitting."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

OUT = Path(__file__).resolve().parent
RUN = OUT.parent / "mi_enrollment_order_v1"
KEY = ["subject", "record", "block"]
ARMS = ("eeg", "hb", "fusion", "eog", "cue", "eog_cue", "nonmotor")
TOL = 2e-14


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same(value, retained):
    np.testing.assert_allclose(value, retained, atol=TOL, rtol=0)


def loss(p, y):
    return -np.where(y, np.log(p), np.log1p(-p))


def check(scores, pred, rows, target, donor_count=0):
    if scores.ndim == 1:
        scores = scores[:, None]
    targets = target[:, None]
    point = pred.reindex(pd.MultiIndex.from_frame(rows[KEY]))
    same(scores.mean(axis=1), point.probability_left)
    same(loss(scores, targets).mean(axis=1), point.log_loss)
    same(np.where(scores == .5, .5, (scores > .5) == targets).mean(axis=1), point.correct)
    np.testing.assert_array_equal(point.first_left, target)
    np.testing.assert_array_equal(point.donor_opportunities, np.full(len(rows), donor_count))


def sample_delta(values):
    draws = np.random.default_rng(7132).integers(len(values), size=(4000, len(values)))
    return values.mean(), np.quantile(values[draws].mean(axis=1), [.025, .975])


def verify():
    summary = json.loads((RUN / "summary.json").read_text())
    for filename, recorded in summary["files"].items():
        assert sha(RUN / filename) == recorded, filename
    fits = json.loads((RUN / "fits_local.json").read_text())
    blocks = pd.read_csv(RUN / "blocks_local.csv")
    pred = pd.read_csv(RUN / "predictions_local.csv")
    methods = {method: f.set_index(KEY) for method, f in pred.groupby("method")}
    arrays = dict(np.load(RUN / "features_local.npz", allow_pickle=False))
    enr = blocks[blocks.scope == "six_label_enrollment"]
    val = blocks[blocks.scope == "later_evaluation"]
    assert len(blocks) == 291 and len(enr) == 30 and len(val) == 200
    assert sorted(val.record.value_counts().tolist()) == [100, 100]
    assert enr.record.eq("session_00").all()
    assert enr.groupby("subject").size().eq(3).all()
    assert enr.index.tolist() == (
        blocks[blocks.record.eq("session_00")].sort_values(KEY).groupby("subject").head(3).index.tolist()
    )
    assert len(fits) == len(enr.subject.unique()) == 10
    assert sorted(f["subject"] for f in fits) == sorted(enr.subject.unique())
    assert not pred.duplicated([*KEY, "method"]).any()
    assert set(pred[KEY].itertuples(index=False, name=None)) == set(val[KEY].itertuples(index=False, name=None))
    support = pd.read_csv(RUN / "support_local.csv")
    planned = support.drop_duplicates(KEY)
    nominal_complete = support[support.complete_pair].drop_duplicates(KEY)
    assert len(planned) == summary["planned_pairs"] == 510
    assert planned.subject.nunique() == summary["planned_people"] == 17
    assert len(nominal_complete) == 324 and nominal_complete.subject.nunique() == 13
    assert not support.extraction_failure.notna().any()
    hard = methods["best_enrolled_unimodal"].log_loss.idxmax()
    case_grid = pd.read_csv(RUN / "cases_local.csv")
    hard_rows = case_grid[case_grid.case.eq("largest_unimodal_log_loss")].set_index(KEY)
    assert set(hard_rows.index) == {hard}
    p_true = hard_rows.probability_left.where(hard_rows.first_left, 1 - hard_rows.probability_left)
    hard_probabilities = dict(zip(hard_rows.method, p_true))
    label = blocks.first_left.to_numpy()
    swap_max = 0.0
    swap_count = donor_count = 0
    for fit in fits:
        person = fit["subject"]
        ev = val[val.subject.eq(person)]
        idx = ev.index.to_numpy()
        y_ev = label[idx]
        people = sorted(set(enr.subject) - {person})
        assert fit["fitted_people"] == len(people) == 9 and fit["enrolled_labels"] == 6
        for arm in ARMS:
            state = fit[arm]
            x = arrays[arm] / np.asarray(state["scale"])
            w = np.asarray(state["population"])
            alpha = state["blend"]

            def template(owner, sign=1):
                c = enr[enr.subject.eq(owner)].index.to_numpy()
                z = x[c]
                return np.linalg.solve(z.T @ z + len(c) * np.eye(z.shape[1]),
                                       z.T @ (sign * (2. * label[c] - 1.)))

            personal = template(person)
            same(personal, state["template"])
            same(template(person, -1), -personal)
            direct = (1 - alpha) * w + alpha * personal
            probability = expit(x[idx] @ direct)
            complement = expit(-x[idx] @ direct)
            same(probability + complement, 1.)
            same(loss(probability, y_ev), loss(complement, ~y_ev))
            swap_max = max(swap_max, float(np.abs(probability + complement - 1.).max()))
            swap_count += len(idx)
            check(probability, methods[arm], ev, y_ev)
            check(expit(x[idx] @ w), methods[arm + "_unadapted"], ev, y_ev)
            check(expit(x[idx] @ personal), methods[arm + "_personal_only"], ev, y_ev)
            check(expit(x[idx] @ ((1 - alpha) * w + alpha * template(person, -1))),
                  methods[arm + "_flipped_calibration"], ev, y_ev)
            donor = np.column_stack([template(other) for other in people])
            check(expit(x[idx] @ ((1 - alpha) * w[:, None] + alpha * donor)),
                  methods[arm + "_other_person"], ev, y_ev, len(people))
            donor_count += len(ev) * len(people)
            if arm == fit["best_unimodal"]:
                assert arm == min(("eeg", "hb"), key=lambda choice: (fit[choice]["inner_loss"], choice))
                check(probability, methods["best_enrolled_unimodal"], ev, y_ev)
        others = blocks[blocks.subject.ne(person)]
        prior = others.groupby(["record", "block"]).first_left.agg(["sum", "count"])
        slot = pd.MultiIndex.from_frame(ev[["record", "block"]])
        schedule = ((prior["sum"] + 1) / (prior["count"] + 2)).reindex(slot, fill_value=.5)
        check(schedule.to_numpy(), methods["schedule"], ev, y_ev)
        check(np.full(len(ev), .5), methods["uniform"], ev, y_ev)
    assert swap_count == summary["swapped_signal_probability_checks"] == 1400
    assert donor_count == 12600
    session = pred.groupby(["subject", "record", "method"])[["log_loss", "correct"]].mean()
    by_class = pred.groupby(["subject", "record", "method", "first_left"]).correct.mean().unstack()
    session["balanced_accuracy"] = by_class.mean(axis=1).where(by_class.count(axis=1).eq(2))
    person = session.groupby(["subject", "method"]).mean()
    for name, target in (("sessions_local", session), ("people_local", person)):
        retained = pd.read_csv(RUN / (name + ".csv")).set_index(target.index.names)
        assert len(retained) == len(target)
        same(target, retained.reindex(target.index)[target.columns])
    for method, expected in summary["evaluation"]["methods"].items():
        row = person.xs(method, level="method")
        for key, column in (("log_loss", "log_loss"), ("accuracy", "correct"),
                            ("balanced_accuracy", "balanced_accuracy")):
            same(row[column].mean(), expected[key])
        assert len(row) == expected["people"]
        assert row.balanced_accuracy.count() == expected["balanced_accuracy_people"]
    tables = [(person, summary["evaluation"]["paired"])]
    tables.extend((session.xs(record, level="record"), values)
                  for record, values in summary["evaluation"]["by_record"].items())
    for frame, comparisons in tables:
        matrix = frame.log_loss.unstack()
        for contrast in comparisons:
            values = (matrix[contrast["reference"]] - matrix.fusion).to_numpy()
            mean, ci = sample_delta(values)
            same(mean, contrast["gain"])
            same(ci, contrast["ci95"])
            assert int((values > 0).sum()) == contrast["favorable"]
    receipt = {"source_summary_sha256": sha(RUN / "summary.json"),
               "source_files_verified": len(summary["files"]), "people": len(fits),
               "qualified_blocks": len(blocks), "enrollment_blocks": len(enr),
               "later_blocks": len(val), "prediction_rows_verified": len(pred),
               "swap_checks": swap_count, "max_swap_absolute_probability_error": swap_max,
               "donor_opportunities_recomputed": donor_count, "independent_refit": False,
               "absolute_tolerance": TOL, "contrast_count_verified": sum(len(rows) for _, rows in tables),
               "difficult_case_record": hard[1], "difficult_case_true_order_probabilities": hard_probabilities}
    (OUT / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return summary, person.reset_index(), session.reset_index()


if __name__ == "__main__":
    verify()
