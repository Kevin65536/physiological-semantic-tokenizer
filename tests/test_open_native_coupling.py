from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import fit_open_native_coupling as trial


def test_optode_shared_pairs_do_not_enter_history_and_geometry_degree_matches():
    config = trial.configuration(trial.DEFAULT)
    target = np.array([1., 0., 0.])
    xyz = np.column_stack((np.linspace(.99, -.99, 8), np.full(8, .1), np.full(8, .1)))
    names = dict(hb=["FpzAFz", "OzPOz", "OzO1", "OzO2", "shares_source", "shares_detector"],
                 eeg=[f"eeg{e}" for e in range(len(xyz))],
                 pairs=[(4, 2), (11, 19), (11, 20), (11, 21), (4, 17), (3, 2)])
    center, posterior, visible, near, far, _ = trial.geometry(xyz, np.broadcast_to(target, (6, 3)), names, config)
    assert center == 0 and posterior == visible == [1, 2, 3]
    assert near == [0, 1, 2, 3] and set(far) == {4, 5, 6, 7}


def test_kernel_zero_weight_is_exact_and_planted_paired_signal_is_detectable():
    rng = np.random.default_rng(212)
    hb = rng.normal(size=(70, 9))
    source = rng.normal(size=(70, 2))
    target = np.broadcast_to(source[:, :1, None], (70, 4, 2)) + rng.normal(scale=.04, size=(70, 4, 2))
    fit, held = np.arange(50), np.arange(50, 70)
    baseline, _ = trial.fitting(target, hb, None, fit, held, [(0.01, 0)])
    pair, _ = trial.fitting(target, hb, source, fit, held, [(0.01, 0), (0.01, 1)])
    np.testing.assert_array_equal(pair[0], baseline[0])
    assert np.square(pair[1] - target[held]).mean() < .05 * np.square(baseline[0] - target[held]).mean()
