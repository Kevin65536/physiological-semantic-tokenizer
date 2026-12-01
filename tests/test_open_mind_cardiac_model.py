import numpy as np
import pytest

from src.foundation.cardiac_rate import (
    BPM_GRID,
    CLARITY_INDEX,
    QUALITY_NAMES,
    SCORE_NAMES,
    CardiacRateReadout,
    RateEvidence,
    consensus_rate,
    eeg_rate_evidence,
    fit_rate_readout,
    optical_rate_evidence,
)


def test_native_independent_periods_and_joint_consensus_on_fixed_grid():
    rng = np.random.default_rng(904)
    eeg_hz, optical_hz, bpm = 250., 1000 / 21, 83.
    eeg_time = np.arange(int(30 * eeg_hz))[:, None] / eeg_hz
    optical_time = np.arange(int(30 * optical_hz))[:, None, None] / optical_hz
    eeg = np.sin(2 * np.pi * bpm / 60 * eeg_time + rng.normal(0, .6, (1, 64)))
    eeg += rng.normal(0, .3, eeg.shape)
    optical = np.sin(2 * np.pi * bpm / 60 * optical_time + rng.normal(0, .6, (1, 5, 3)))
    optical += rng.normal(0, .15, optical.shape)
    left = eeg_rate_evidence(eeg, eeg_hz)
    right = optical_rate_evidence(optical, optical_hz)
    np.testing.assert_array_equal(BPM_GRID, np.arange(36, 199))
    assert left.scores.shape == right.scores.shape == (163, len(SCORE_NAMES))
    assert min(left.quality[CLARITY_INDEX], right.quality[CLARITY_INDEX]) > .55
    assert right.quality[QUALITY_NAMES.index("wavelength_consensus")] > .55
    assert abs(consensus_rate(left, None) - bpm) <= 2
    assert abs(consensus_rate(None, right) - bpm) <= 2
    assert abs(consensus_rate(left, right) - bpm) <= 2


def test_common_mode_and_optical_mask_interventions_are_local():
    sample_rate = 50.
    time = np.arange(int(30 * sample_rate)) / sample_rate
    common = 4 * np.sin(2 * np.pi * 1.20 * time)
    scalp = np.tile(np.sin(2 * np.pi * 1.8 * time)[:, None], (1, 64))
    scalp[:, ::2] *= -1
    scalp += common[:, None]
    assert abs(consensus_rate(eeg_rate_evidence(scalp, sample_rate), None) - 72) <= 2
    changed = eeg_rate_evidence(scalp, sample_rate, remove_common=True)
    assert abs(consensus_rate(changed, None) - 108) <= 2

    optical = np.tile(np.sin(2 * np.pi * 1.4 * time)[:, None, None], (1, 4, 3))
    optical[:, -1] = 1e10
    valid = np.array([True, True, True, False])
    a = optical_rate_evidence(optical, sample_rate, valid=valid)
    optical[:, -1] = -99.e10
    b = optical_rate_evidence(optical, sample_rate, valid=valid)
    np.testing.assert_array_equal(a.scores, b.scores)
    np.testing.assert_array_equal(a.quality, b.quality)
    assert a.quality[QUALITY_NAMES.index("usable_site_fraction")] == .75
    assert np.isnan(consensus_rate(None, optical_rate_evidence(optical, sample_rate, valid=~np.ones(4, bool))))


def test_flat_or_uncovered_input_stays_missing_and_auxiliary_leads_are_refused():
    a = eeg_rate_evidence(np.ones((600, 64)), 20.)
    assert not a.available
    with pytest.raises(ValueError, match="64 registered scalp"):
        eeg_rate_evidence(np.ones((600, 65)), 20.)
    with pytest.raises(ValueError, match="cannot cover"):
        optical_rate_evidence(np.ones((180, 2, 3)), 6.)
    optical = np.ones((600, 2, 3))
    optical[..., :] = np.nan
    assert not optical_rate_evidence(optical, 20.).available


def _evidence(bpm, quality=None):
    prior = np.exp(-.5 * ((BPM_GRID - bpm) / 3.) ** 2)
    return RateEvidence(np.tile(prior[:, None], (1, len(SCORE_NAMES))),
                        np.ones(len(QUALITY_NAMES)) if quality is None else quality)


def test_candidate_softmax_optimizes_and_replays_without_peak_in_quality_model():
    truth = np.tile([56., 72., 103., 147.], 4)
    eeg = [_evidence(bpm) if i % 2 else None for i, bpm in enumerate(truth)]
    optical = [_evidence(bpm) if i % 3 else None for i, bpm in enumerate(truth)]
    trained = fit_rate_readout(eeg, optical, truth, ridge=.002)
    new_bpm = [65., 119., 151.]
    eeg_eval = [_evidence(65.), None, _evidence(151.)]
    optical_eval = [_evidence(65.), _evidence(119.), None]
    np.testing.assert_allclose(trained.predict(eeg_eval, optical_eval), new_bpm, atol=2)
    probabilities = trained.predict_proba(eeg_eval, optical_eval)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.)
    restored = CardiacRateReadout(trained.coefficients.copy(), trained.waveforms)
    np.testing.assert_array_equal(restored.predict_proba(eeg_eval, optical_eval), probabilities)
    no_waveforms = fit_rate_readout(eeg, optical, truth, ridge=.03, waveforms=False)
    modified = [_evidence(45) if view is not None else None for view in optical_eval]
    np.testing.assert_array_equal(no_waveforms.predict_proba(eeg_eval, optical_eval),
                                  no_waveforms.predict_proba(eeg_eval, modified))
