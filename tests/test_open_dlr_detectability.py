import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "experiments" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from fit_open_dlr_detectability import (CONFIG, Scenario, config, constructed_targets, design, predict, scramble)
from fit_open_dlr_coupling import solve_pair


def test_frozen_design_and_fitting_only_power_calibration():
    cfg, _ = config(CONFIG)
    rng = np.random.default_rng(19)
    truth = rng.normal(size=(22, 4, 2)) + 2
    frontal, late_short = rng.normal(size=(22, 6)), rng.normal(size=(22, 8))
    fit = np.arange(14)
    scenarios = [Scenario("unperturbed", 0., 1), Scenario("paired_theta", .10, 1),
                 Scenario("paired_late_short", .10, 1)]
    draw, power, product = constructed_targets(truth, frontal, late_short, fit, scenarios, {},
                                                cfg["simulation"]["envelope"])
    np.testing.assert_array_equal(draw[0], truth.reshape(22, -1))
    np.testing.assert_allclose(power[:, fit].mean(1), [0., .10, .10], atol=1e-14)
    np.testing.assert_array_equal(product[0], 0.)
    modified = truth.copy()
    modified[14:] += 1000
    other, other_power, _ = constructed_targets(modified, frontal, late_short, fit, scenarios, {},
                                                  cfg["simulation"]["envelope"])
    np.testing.assert_allclose(other - modified.reshape(22, -1), draw - truth.reshape(22, -1), atol=1e-12)
    np.testing.assert_array_equal(power, other_power)
    displacement = (draw[1] - draw[0]).reshape(22, 4, 2)
    assert (displacement[:, :, 0] * displacement[:, :, 1] <= 0).all()


def test_independent_shuffle_uses_all_recipients_and_native_gap():
    times = np.tile(np.arange(5) * 25., 8)
    group = np.repeat(np.arange(8), 5)
    meta = pd.DataFrame(dict(subject=group // 4, block=(group % 4) // 2, phase=group % 2,
                             eeg_time=times, optical_time=250. + times))
    original = (group * 5) + (np.arange(len(times)) % 5 + 1) % 5
    randomized = scramble(meta, original, 20.25, 54)
    np.testing.assert_array_equal(np.sort(randomized), np.arange(len(times)))
    np.testing.assert_array_equal(group[randomized], group)
    assert (np.abs(times[randomized] - times) >= 20.25).all()
    assert (randomized != original).all()


def test_vectorized_prediction_replays_original_kernel_and_substitution():
    rng = np.random.default_rng(606)
    fit = np.arange(18)
    held = np.arange(18, 29)
    history = rng.normal(size=(29, 11))
    frontal = rng.normal(size=(29, 6))
    evaluated = frontal[::-1]
    truth = rng.normal(size=(4, 29, 4, 2))
    for weight in (0., .125, 1.):
        train, evaluate = design(history, frontal, fit, held, weight, evaluated)
        actual = predict(train, evaluate, truth[:, fit].reshape(len(truth), len(fit), -1), .05)
        expected = np.stack([
            solve_pair(history, frontal, y, fit, held, .05, weight, evaluated=evaluated)[0]
            for y in truth
        ])
        np.testing.assert_allclose(actual, expected.reshape(actual.shape), atol=1e-13, rtol=1e-13)
