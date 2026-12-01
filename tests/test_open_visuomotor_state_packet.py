import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from src.foundation.visuomotor_state_packet import (
    StateBook,
    align_centers,
    fit_sensor,
    grouped_weights,
    pack_states,
    unpack_states,
)


def test_packet_exhausts_byte_values_and_round_trips_without_hidden_state():
    a = np.repeat(np.arange(16, dtype=np.uint8), 16)
    b = np.tile(np.arange(16, dtype=np.uint8), 16)
    np.testing.assert_array_equal(pack_states(a, b), np.arange(256, dtype=np.uint8))
    np.testing.assert_array_equal(unpack_states(pack_states(a, b)), np.stack([a, b]))
    with pytest.raises(ValueError):
        pack_states(a + 16, b)


def test_each_person_and_their_blocks_have_equal_source_mass():
    w = grouped_weights(["a", "a", "a", "b"], [1, 1, 2, 1])
    np.testing.assert_allclose(w, [0.125, 0.125, 0.25, 0.5])


def test_source_book_replays_visible_coordinates_and_seed_alignment():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(520, 5))
    with threadpool_limits(limits=1):
        for mode in ("vector", "product", "full_byte"):
            book = fit_sensor(x, np.ones(len(x)) / len(x), 34, mode)
            replay = StateBook.restore(book.arrays("eeg"), "eeg")
            ids = book.encode(x)
            np.testing.assert_array_equal(ids, replay.encode(x))
            assert np.square(x - replay.decode(ids)).mean() < np.square(x - x.mean(0)).mean()
            np.testing.assert_array_equal(align_centers(book, replay), np.arange(len(book.centers)))


def test_two_clock_histories_exclude_overlap_and_match_other_separate_history():
    import pandas as pd
    from src.foundation.visuomotor_state_packet import disjoint_histories

    t = np.arange(30) * 5.0
    meta = pd.DataFrame(
        dict(
            trial=np.arange(30),
            subject="a",
            block=2,
            difficulty="hard",
            target_tag=1,
            phase=np.arange(30) / 171,
            eeg_start_s=t - 2,
            eeg_end_s=t - 0.5,
            optical_start_s=t - 13,
            optical_end_s=t - 1,
        )
    )
    own, other = disjoint_histories(meta)
    assert tuple(own[:5]) == (-1, -1, -1, 0, 1)
    assert other[5] == -1 and other[6] == 0


def test_planted_transition_beats_destination_prior():
    from src.foundation.visuomotor_state_packet import brier, transition_probabilities

    states = np.tile(np.arange(16), 40)
    cells = np.zeros(len(states), int)
    tr = np.arange(320)
    prior, table = transition_probabilities(cells, states, states, tr, np.ones(len(tr)) / len(tr))
    assert (
        brier(table[cells[320:], states[320:]], states[320:]).mean()
        < brier(prior[cells[320:]], states[320:]).mean()
    )
