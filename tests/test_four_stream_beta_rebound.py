from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_four_stream_beta_rebound as score


def test_frozen_left_right_event_contrast_has_no_postcue_in_negative():
    raw = np.zeros((2, 2, 4, 15, 8))
    raw[:, 0, 2, score.ACTIVE, 3] = [[1], [2]]
    raw[:, 0, 2, score.TAIL, 3] = [[2], [5]]
    raw[:, 0, 3, score.TAIL, 3] = [[10], [4]]
    raw[:, 0, 2, 1, 3] = [11, 22]
    beta, pre = score.contrast(raw)
    np.testing.assert_array_equal(beta, [-9, -1])
    np.testing.assert_array_equal(pre, [11, 22])


def test_fixed_sign_recovers_only_the_planted_response():
    fitted = score.synthetic()
    assert fitted["planted"]["passed"]
    assert not fitted["sign_reversed"]["passed"]


def test_hard_beta_prediction_preserves_event_id(monkeypatch):
    events = pd.DataFrame(dict(id=["native-A", "native-B"], task="wg", dataset="test",
                              subject=["a", "b"], record="wg", event=0, condition=["WG", "BL"]))
    measured = np.array([1.0, -1.0])
    representation = np.zeros((2, 4, 4, 15, 2))
    monkeypatch.setattr(score, "nested", lambda *args, **kwargs: (np.ones((2, 1)), np.ones((2, 1)), []))
    out, _, _ = score.fidelity(events, measured, representation, representation)
    assert out.id.equals(events.id)
    np.testing.assert_array_equal(out.id_beta_db, [1.0, 1.0])
