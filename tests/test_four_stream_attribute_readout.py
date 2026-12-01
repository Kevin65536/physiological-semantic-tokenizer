"""Train-only physical calibration fits both independent inputs and ignores held-out targets."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from score_four_stream_attribute_readout import calibrate, lookup, temporal_mean


def test_attribute_map_is_fitted_only_on_training_subjects():
    rng = np.random.default_rng(4)
    books = [rng.normal(size=(10, 3)), rng.normal(size=(11, 3))]
    ids = np.stack([rng.integers(0, len(b), (16, 4, 15)) for b in books], 1)
    target = (books[0][ids[:, 0], :1] - books[1][ids[:, 1], 1:2])
    fit = np.arange(10)
    model = calibrate(ids, books, target, fit)
    held = ids[10:]
    error = {k: np.mean((lookup(m, held) - target[10:])**2) for k, m in model.items()}
    assert error["SO"] < min(error["S"], error["O"]) / 100
    target[10:] += 99
    changed = calibrate(ids, books, target, fit)
    np.testing.assert_array_equal(lookup(changed["SO"], held), lookup(model["SO"], held))


def test_six_second_kernel_stays_inside_each_event_and_site():
    x = np.zeros((2, 4, 15, 1))
    x[1, 0, -1] = 1
    expected = np.zeros_like(x)
    expected[1, 0, -2:, 0] = [0.25, 0.75]
    np.testing.assert_array_equal(temporal_mean(x, [0.25, 0.5, 0.25]), expected)
