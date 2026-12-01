"""Exact adjacency, donor strata and detached wire reconstruction for color completion."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import fit_open_hb_color_completion as run


def test_predecessors_respect_native_gaps_and_locations():
    columns = [*run.SLOT, "source_status"]
    ledger = pd.DataFrame([
        ("A", "r", "e", "S1", 0, "scored"),
        ("A", "r", "e", "S1", 1, "failure"),
        ("A", "r", "e", "S1", 2, "scored"),
        ("A", "r", "e", "S1", 3, "scored"),
        ("A", "r", "e", "S2", 1, "scored"),
        ("A", "r", "f", "S1", 4, "scored"),
    ], columns=columns)
    wave = np.broadcast_to(np.array([0, 2, 3, 8, 9])[:, None, None], (5, 60, 2))
    panel = run.adjacent_pairs(ledger, wave)
    assert panel.ledger.pair_status.tolist() == ["no_adjacent_clip", "source_unavailable", "adjacent_unavailable",
                                                 "scored", "no_adjacent_clip", "no_adjacent_clip"]
    np.testing.assert_array_equal(panel.samples[0, :, 0, 0], [2, 3])
    x, y = run.normalized(panel, visible=0)
    np.testing.assert_array_equal(x, np.zeros((1, 12)))
    np.testing.assert_array_equal(y, np.zeros((1, 6)))


def test_training_donors_move_only_hidden_target_by_event_and_held_use_a_different_person():
    rows = []
    for person in ("A", "B", "C"):
        for event in range(3):
            for site in ("S1", "S2"):
                rows.append((person, "r", f"{person}{event}", site, 2, "MA", 40 * event))
    ledger = pd.DataFrame(rows, columns=[*run.SLOT, "condition", "hb_start"])
    train = run.train_derangement(ledger)
    assert (train >= 0).all() and len(set(train)) == len(train)
    for j, donor in enumerate(train):
        assert ledger.subject.iloc[j] == ledger.subject.iloc[donor]
        assert ledger.site.iloc[j] == ledger.site.iloc[donor]
        assert abs(ledger.hb_start.iloc[j] - ledger.hb_start.iloc[donor]) >= 30
    held = run.held_donors(ledger)
    assert (held >= 0).all()
    for j, donor in enumerate(held):
        assert ledger.subject.iloc[j] != ledger.subject.iloc[donor]
        assert ledger.site.iloc[j] == ledger.site.iloc[donor] and ledger["clip"].iloc[j] == ledger["clip"].iloc[donor]


def test_sender_width_and_actual_nibble_bytes(tmp_path):
    calls = []

    class Book:
        def __init__(self, width):
            self.width = width

        def encode(self, visible, mode):
            assert visible.ndim == 2 and visible.shape[1] == self.width
            calls.append((self.width, len(visible), mode))
            return (visible[:, -1] > 0).astype(int)

        def decode(self, indices, mode):
            return np.broadcast_to(indices[:, None, None], (len(indices), 2, 6))

    models = {"predictive": Book(12), "mispaired": Book(12), "current_only": Book(6)}
    x = np.ones((5, 12))
    donor = np.array([1, -1, 0, 4, 2])
    output, wire, matched = run.packet_predictions(models, x, donor, tmp_path / "packets.npz")
    assert len(calls) == 5
    assert wire["predictive"] == {"bits_per_slot": 4, "slots": 5, "packed_bytes": 3}
    assert wire["held_donor"]["packed_bytes"] == 2
    np.testing.assert_array_equal(matched, [0, 2, 3, 4])
    np.testing.assert_array_equal(output["predictive"], np.ones((5, 2, 6)))
    with np.load(tmp_path / "packets.npz", allow_pickle=False) as packed:
        assert set(packed) == set(wire)
        assert packed["predictive"][-1] & 15 == 0
