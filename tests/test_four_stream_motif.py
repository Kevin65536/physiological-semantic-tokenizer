from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import evaluate_four_stream_motif as motif


def test_exact_null_varies_motif_with_transition_and_dwell_fixed():
    sequence = np.array([1, 3, 3, 0, 3, 1, 3, 0, 0, 0, 1, 3, 3, 2, 2])
    original = motif.run_blocks(sequence)
    sample = motif.exact_transition_dwell_sampler(original)
    expected_bouts = Counter((block[0], len(block)) for block in original)
    expected_transitions = Counter(zip(sequence[:-1], sequence[1:]))
    rng = np.random.default_rng(95)
    observed_counts = set()
    for _ in range(100):
        candidate = sample(rng)
        assert candidate[0] == sequence[0]
        assert Counter((b[0], len(b)) for b in motif.run_blocks(candidate)) == expected_bouts
        assert Counter(zip(candidate[:-1], candidate[1:])) == expected_transitions
        observed_counts.add(motif.motif_mask(candidate, [1, 3, 3]).sum())
    assert len(observed_counts) > 1


def test_exact_null_supports_constant_and_single_transition():
    rng = np.random.default_rng(9)
    for sequence in (np.ones(15, dtype=int), np.repeat([1, 3], [10, 5])):
        candidate = motif.exact_transition_dwell_sampler(motif.run_blocks(sequence))(rng)
        np.testing.assert_array_equal(candidate, sequence)


def test_physical_trajectory_relative_to_first_two_seconds():
    wave = np.arange(300 * 2).reshape(1, 300, 2)
    centered = motif.slot_values(wave, np.array([3]))
    np.testing.assert_array_equal(centered[0, :20].mean(0), [0, 0])
    np.testing.assert_array_equal(centered[0, -20:].mean(0), [80, 80])
    assert motif.event_phase(-5, 1) == "crosses_phase"
    assert motif.event_phase(3, 9) == "activity"
    assert motif.event_phase(13, 19) == "post_activity"
