from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_four_stream_support_routing as run


def test_support_excludes_private_words_and_held_people_from_calibration():
    subjects = np.repeat(["a", "b", "c", "d", "e", "f"], 2)
    folds = np.repeat([0, 0, 1, 1, 2, 2], 2)
    ids = np.broadcast_to(np.repeat(np.arange(1, 7), 2)[:, None, None, None], (12, 4, 4, 15)).copy()
    ids[:, :, :, :5] = 0
    params = dict(vocab_sizes=[8] * 4, min_slots=10, min_people=3)
    board, ranks, cdf = run.reliability(ids, subjects, folds, params)
    np.testing.assert_array_equal(board, np.full((12, 4), 20))
    np.testing.assert_array_equal(ranks, np.full((12, 2), 0.5))
    ids[folds == 0, :, :, :] = 0
    changed, _, next_cdf = run.reliability(ids, subjects, folds, params)
    np.testing.assert_array_equal(changed[folds == 0], np.full((4, 4), 60))
    assert [row for row in cdf if row["outer_fold"] == 0] == [row for row in next_cdf if row["outer_fold"] == 0]


def test_router_uses_only_disagreement_and_prespecified_tie_fallback():
    eeg = np.array(["A", "B", "A", "A"])
    hb = np.array(["A", "A", "B", "B"])
    additive = np.array(["B", "A", "A", "B"])
    weights = np.array([[0, 1], [.8, .1], [0, .9], [.5, .5]])
    routed, choices = run.route(eeg, hb, weights, additive)
    np.testing.assert_array_equal(routed, ["A", "B", "B", "B"])
    np.testing.assert_array_equal(choices, ["agree", "eeg", "hb", "additive"])


def test_only_stored_train_prefix_and_fixed_within_person_exchange(tmp_path):
    file = tmp_path / "stored.npz"
    ids = np.zeros((5, 4, 4, 15), dtype=np.uint16)
    ids[3:] = 50000
    np.savez(file, ids=ids, events=["a", "b", "c", "held", "held2"])
    with ZipFile(file) as archive:
        np.testing.assert_array_equal(run.prefix(archive, "ids.npy", 3, (4, 4, 15)), ids[:3])
        np.testing.assert_array_equal(run.prefix(archive, "events.npy", 3, ()), ["a", "b", "c"])
    meta = pd.DataFrame(dict(subject=["a", "b", "a", "b"], record=["one"] * 4,
                             eeg_start=[0, 2, 60, 50], event=[0, 0, 2, 2], id=list("abcd")))
    np.testing.assert_array_equal(run.fixed_exchange(meta), [2, 3, 0, 1])


def test_contract_binds_existing_thresholds():
    contract = yaml.safe_load(run.CONFIG.read_text())
    run.check(contract)
    contract["scope"]["split"] = "development"
    with pytest.raises(ValueError, match="training-only"):
        run.check(contract)
