"""Same-port donor intervention and participant aggregation on synthetic rows."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_open_cmx_cardiac_common_mode as car


def test_fitted_and_test_donor_ports_all_use_the_reproduced_car_tensor():
    old, new = {}, {}
    for name, val in (("eeg", .1), ("eeg_car", .4), ("optical", .7)):
        for field, tensor in (
            ("available", np.array([True, True])),
            ("scores", np.stack([np.full((163, 5), val), np.full((163, 5), val + .1)])),
            ("quality", np.stack([np.full(8, val), np.full(8, val + .1)])),
            ("physical_bpm", np.array([70, 80])),
        ):
            key = f"full_{name}_{field}"
            old[key] = tensor.copy()
            new[key] = tensor.copy() if field == "available" else tensor + .01
    new["full_eeg_car_available"][1] = False
    pack, fallback = car.common_mode_pack(old, new, "full")
    assert fallback == {"eeg": 1, "optical": 0}
    fields = car.primary.features(pack, "full")
    both = np.array([0, 1])
    donor = np.array([1, 0])
    e, o = car.primary.inputs(fields, "fusion", both, donor)
    de, do = car.primary.inputs(fields, "donor_eeg_fit", both, donor)
    assert (e[0].scores[0, 0], e[1].scores[0, 0]) == pytest.approx((.41, .5))
    assert de[0] is e[1] and de[1] is e[0]
    assert do[0] is o[0] and do[1] is o[1]
    np.testing.assert_allclose(old["full_eeg_scores"][:, 0, 0], [.1, .2])


def test_exhaustive_donors_include_unlabelled_people_and_pair_the_same_source_for_task_difference():
    a, b = car.primary.TASKS
    roster = pd.DataFrame([
        ("A", "ses-03", a, "validation"), ("A", "ses-03", b, "validation"),
        ("B", "ses-03", a, "validation"), ("B", "ses-03", b, "validation"),
        ("C", "ses-03", a, "validation"), ("C", "ses-03", b, "validation"),
        ("D", "ses-03", a, "train"), ("E", "ses-02", b, "validation"),
    ], columns=[*car.KEYS, "split"])
    valid_eeg = np.array([True, True, True, True, True, False, True, True])
    pairs = car.enumerate_donors(roster, [0, 1], valid_eeg)
    np.testing.assert_array_equal(pairs, [[0, 2], [0, 4], [1, 3]])
    reference = np.array([60., 70., np.nan, np.nan, np.nan, np.nan, np.nan, np.nan])
    people, changes, opportunities = car.exhaustive_errors(roster, pairs, reference, reference, np.array([70., 90., 80.]))
    assert people.to_dict() == {"A": 15.}
    assert changes.to_dict() == {"A": 0.}
    assert opportunities["paired_task_donor_opportunities"] == 1
    assert opportunities["donor_replacements"] == 3 and opportunities["distinct_donor_people"] == 2


def test_exact_reproduction_requires_identity_and_rate_for_every_held_record():
    prior = pd.DataFrame([("A", "ses-03", "mentalarithmetic", 72.5, 71., "fusion_common_removed")],
                         columns=[*car.KEYS, "measured", "estimated", "method"])
    now = prior.assign(method="fusion")
    car.verify_paired(now, prior)
    with pytest.raises(AssertionError):
        car.verify_paired(now.assign(estimated=72.), prior)
    with pytest.raises(AssertionError):
        car.verify_paired(now.assign(task="nbackarithmetic"), prior)
