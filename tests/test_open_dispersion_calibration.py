import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from score_open_dispersion_calibration import multiplier, quantile_bins, ranks


def test_training_only_person_balanced_bins_and_within_person_rank():
    scale = np.array([1., 2., 3., 10.])
    people = np.array(["a", "a", "a", "b"])
    dev_scale = np.array([.5, 1.99, 5., 11., 808.])
    edges, slots = quantile_bins(scale, people, dev_scale, [.25, .5, .75])
    np.testing.assert_array_equal(edges, [2, 3, 10])
    np.testing.assert_array_equal(slots, [1, 1, 3, 4, 4])
    events = pd.DataFrame(dict(
        subject=["a"] * 3 + ["b"] * 3,
        event_multiplier=[1, 2, 3] * 2,
        standardized_abs_error=[1, 2, 3, 30, 20, 10],
    ))
    assert ranks(events) == [
        dict(subject="a", events=3, spearman=1.),
        dict(subject="b", events=3, spearman=-1.),
    ]


def test_multiplier_uses_scale_not_variance():
    cell_scale2 = np.array([[2., 4.]])
    values = np.array([1., 2.])
    scale2 = values[:, None, None] ** 2 * cell_scale2
    np.testing.assert_array_equal(multiplier(scale2, cell_scale2), values)
