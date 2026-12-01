import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
runner = importlib.import_module("train_open_dispersion")


def test_strict_features_swap_only_eeg_and_fix_physical_variance():
    rng = np.random.default_rng(49)
    hb = rng.normal(size=(8, 4, 300, 2))
    eeg = rng.normal(size=(8, 4, 15, 5))
    cond = np.eye(3)[np.arange(8) % 3]
    donor = np.roll(np.arange(8), 1)
    inputs = runner.features(hb, eeg, cond, donor)
    width = inputs["hb"].shape[1]
    np.testing.assert_array_equal(inputs["paired"][:, :width], inputs["donor"][:, :width])
    np.testing.assert_array_equal(inputs["paired"][donor, width:], inputs["donor"][:, width:])
    with pytest.raises(ValueError):
        runner.features(hb, eeg, cond, np.zeros(8, int))
    scores = runner.event_metrics(np.zeros((8, 4, 3, 2)), np.full((8, 4, 3, 2), 4.0))
    np.testing.assert_allclose(scores["coverage90"], 1.)
    np.testing.assert_allclose(scores["width90"], 2 * 2 * 1.644853627)
