import numpy as np

from src.foundation import visuomotor_optical_detectability as detect
from src.foundation.visuomotor_optical_fir import event_fir, fit_optical_ridge


def test_native_plant_has_smooth_peak_and_sums_opposite_overlapping_events():
    time = np.arange(0., 30., .01)
    pulse = detect.smooth_pulse(time, [1., 9., np.nan], [1., -1., 100.])
    assert pulse[100] == 0. and pulse[900] == 1. and pulse[1700] == -1.
    assert not np.any(pulse[2500:])
    early = detect.smooth_pulse(time, [1.], [1.])
    assert np.isclose(early[500:900].mean(), detect.UNIT_LEVEL_4_TO_8, atol=.002)
    assert np.isclose(pulse[1100], early[1100]-np.sin(np.pi*2/16)**2)


def test_two_basis_ridge_predictions_match_all_independent_source_fits():
    rng = np.random.default_rng(850)
    n = 671
    x = rng.normal(size=(n, 14)); x[:, 1] = 5.
    y = .3*x[:,8] + rng.normal(size=n)
    g = .5*x[:,9] + rng.normal(size=n)
    people = np.repeat(np.arange(7), [85,99,100,92,94,106,95])
    blocks = np.arange(n) % 2
    held = rng.normal(size=(421,14))
    amplitudes = np.array([0., .0005, -.0015, .005, -.015])
    folds = detect.source_folds(people, blocks)
    affine = detect.fit_affine_targets(x, y, g, amplitudes, folds)
    for j, a in enumerate(amplitudes):
        direct = fit_optical_ridge(x, y + a*g, people, blocks)
        assert direct.ridge == affine.penalties[j]
        np.testing.assert_allclose(affine.predict(held)[:, j], direct.predict(held), atol=2e-13)
        np.testing.assert_allclose(affine.validation_mae[:,j], list(direct.cv_mae_od.values()), atol=2e-13)


def test_holdout_projection_recovers_known_physical_level_without_refitting():
    time = np.arange(0., 60., .1)
    events = [3.3, 9.1, 12.8, 32.6, 47.]
    side = [1., -1., -1., 1., -1.]
    g = detect.smooth_pulse(time, events, side)
    x = event_fir(time, events, np.ones((5,1)))
    assert not np.allclose(g, x[:,0])
    groups = ((np.arange(220),), (np.arange(220, 460), np.arange(460, len(g))))
    a = np.array([0., -.01, .02])
    projection = detect.hold_projection(g[:,None]*a, g, groups)
    np.testing.assert_allclose(projection, np.tile(a*detect.UNIT_LEVEL_4_TO_8, (2,1)), atol=1e-15)
    np.testing.assert_allclose(detect.wilson(0,40), [0.,.08762], atol=.0001)
