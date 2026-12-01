"""Metadata-only history selection and preservation of the current visible color."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_open_hb_color_history_replay as replay


def test_cmx_all_nonadjacent_sources_and_exact_other_person_history_slot():
    history = pd.DataFrame(
        [(person, site, clip) for person in ("A", "B", "C") for site in ("one", "two")
         for clip in range(29) if (person, site, clip) != ("C", "one", 4)],
        columns=["subject", "site", "clip"],
    )
    target = pd.DataFrame([("A", "one", 5)], columns=history.columns)
    same, other = replay.cmx_pairs(target, history)
    np.testing.assert_array_equal(np.bincount(replay.cmx_phase(np.arange(29))), [10, 9, 10])
    assert history.loc[same[:, 1], "clip"].tolist() == [0, 1, 2, 7, 8, 9]
    assert history.loc[other[:, 1], ["subject", "site", "clip"]].values.tolist() == [["B", "one", 4]]


def test_replay_changes_only_history_and_keeps_same_targets():
    class Book:
        def encode(self, substitute, mode):
            assert mode == "predictive"
            self.seen = substitute
            return np.arange(len(substitute))

    actual = np.arange(36).reshape(3, 12)
    history = -np.arange(18).reshape(3, 6)
    same = np.array([[0, 1], [1, 2], [1, 0]])
    other = np.array([[0, 2], [1, 0], [2, 1]])
    common, same, other = replay.common_pairs(same, other)
    np.testing.assert_array_equal(common, [0, 1])
    book = Book()
    code = replay.replay_codes(book, actual, history, same)
    np.testing.assert_array_equal(code, [0, 1, 2])
    np.testing.assert_array_equal(book.seen[:, :6], history[same[:, 1]])
    np.testing.assert_array_equal(book.seen[:, 6:], actual[same[:, 0], 6:])
    assert np.logical_not(other[:, 0] == 2).all()
