import numpy as np

from src.foundation.visuomotor_optical_fir import (
    MIRRORED_PATHS, event_fir, fit_optical_ridge, optical_density_views, residualized_rank,
    same_target_donor,
)


def test_native_boxes_sum_overlapping_events_and_exclude_the_right_edge():
    time = np.arange(0., 20., .1)
    events = np.array([.04, 1., 2., np.nan])
    weights = np.array([[2.], [3.], [-1.], [70.]])
    design = event_fir(time, events, weights)
    first = design[:, 0]
    assert first[0] == 0
    assert first[1] == 2
    assert first[10] == 5
    assert first[20] == 4
    assert first[21] == 2
    assert first[30] == -1
    assert first[40] == 0
    assert np.allclose(design[30, :2], [-1., 5.])


def test_optical_left_minus_right_in_original_wavelength_coordinates():
    raw = np.full((160, 44, 2), 10.)
    baseline = np.arange(len(raw)) < 70
    for pair, value in zip(MIRRORED_PATHS, (.08, .14, .20), strict=True):
        raw[70:, pair[0]-1, 0] *= np.exp(-value)
        raw[70:, pair[1]-1, 1] *= np.exp(-2*value)
    raw[75, MIRRORED_PATHS[0][0]-1, 0] = 0.
    raw[76, [p[0]-1 for p in MIRRORED_PATHS[:2]], 1] = -1.
    result = optical_density_views(raw, baseline)
    np.testing.assert_allclose(result.difference[74], [.14, -.28])
    np.testing.assert_allclose(result.difference[75], [.17, -.28])
    assert np.isnan(result.difference[76, 1])
    np.testing.assert_allclose(result.anterior_common, 0)


def test_planted_signed_fir_transfers_between_people_and_repeated_hand_is_rank_deficient():
    rng = np.random.default_rng(903)
    time = np.arange(0, 90, .1)
    source_base, source_signed, observed, people = [], [], [], []
    pulse = np.array([0., .2, .8, .5, .15, 0., 0., 0.]) * .03
    for person in range(7):
        t = np.arange(3, 70, 3) + rng.uniform(-.2, .2, 23)
        s = rng.choice([-1., 1.], len(t))
        common = event_fir(time, t, np.ones((len(t), 1)))
        signed = event_fir(time, t, s[:, None])
        source_base.append(common)
        source_signed.append(signed)
        observed.append(.005 + common @ (pulse * .2) + signed @ pulse + rng.normal(0, .002, len(time)))
        people.extend([str(person)] * len(time))
    source = np.concatenate(source_base[:-1]); signed = np.concatenate(source_signed[:-1])
    target = np.concatenate(observed[:-1]); group = people[:-len(time)]
    original = fit_optical_ridge(np.column_stack((source, signed)), target, group, np.zeros(len(target)))
    null = fit_optical_ridge(source, target, group, np.zeros(len(target)))
    prediction = original.predict(np.column_stack((source_base[-1], source_signed[-1])))
    naive = null.predict(source_base[-1])
    assert np.mean(abs(prediction - observed[-1])) < .15 * np.mean(abs(naive - observed[-1]))
    np.testing.assert_allclose(original.coefficients[-8:], pulse, atol=.001)
    same_hand = residualized_rank(source, np.column_stack((signed, signed)))
    assert same_hand['numerical_rank'] == 8
    assert same_hand['condition_number'] is None
    assert same_hand['max_abs_partial_correlation'] > .999999


def test_donors_keep_the_target_and_do_not_share_slow_response_support():
    times = [0., 12., 16., 18., 37., 61.]
    targets = [1, 1, 1, 2, 1, 1]
    phase = [.20, .22, .25, .21, .37, .38]
    donors = same_target_donor(times, targets, phase, [3.]*6, [1, 1, 1, 1, 1, 0])
    assert donors.tolist() == [2, 4, 0, -1, 2, -1]


def test_runner_censors_ambiguous_events_and_keeps_true_and_donor_support(monkeypatch):
    import importlib
    import sys
    from pathlib import Path

    import pandas as pd

    scripts = Path(__file__).resolve().parents[1] / 'experiments/scripts'
    monkeypatch.syspath_prepend(str(scripts))
    runner = importlib.import_module('fit_open_visuomotor_optical_fir')
    native_time = np.arange(.1, 220., .1)
    intensity = np.full((len(native_time), 44, 2), 100.)
    events = pd.DataFrame({
        'subject': ['sub1']*4, 'split': ['train']*4, 'block': [2]*4,
        'display_eeg_s': [50., np.nan, 85., 120.], 'optical_clock_slope': [1.]*4,
        'optical_clock_offset_s': [0.]*4, 'block_end_eeg_s': [160.]*4,
        'optical_clock_status': ['ok']*4, 'position_sample': np.array([50.2, 75.2, 85.2, 120.2])*500,
        'joystick_start_nominal_eeg_s': [50.5, np.nan, 85.6, 120.7],
        'button_eeg_s': [50.7, 76., 86.0, 121.1], 'side': [1., -1., 1., 1.],
        'phase': [.25, .30, .35, .40], 'soa_s': [3.]*4, 'mirror_height': [2., 1., 2., 2.],
        'donor_index': [2, -1, 3, 2], 'posterior_residual_uv': [1., np.nan, 2., -1.],
        'frontal_residual_uv': [1., np.nan, .5, -1.], 'central_residual_uv': [1., np.nan, .5, -1.],
    })
    wave = np.tile((695., 830.), (44, 1))
    chunk, ledger = runner.prepare_block(events, native_time, intensity, wave, events)
    assert ledger['status'] == 'qualified' and ledger['removed_ambiguous_native_samples'] > 0
    assert (chunk.time[chunk.mask(0)] >= 91.2).all()
    assert chunk.time.max() < 160.
    true = chunk.erp['posterior']
    donor = chunk.erp['posterior_donor']
    assert not np.allclose(true, donor)
    assert np.array_equal(np.any(true != 0., axis=1), chunk.erp_active)
    assert np.array_equal(np.any(donor != 0., axis=1), chunk.erp_active)
    assert sys.modules[runner.__name__] is runner
