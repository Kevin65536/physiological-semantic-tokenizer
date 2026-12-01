import numpy as np
import pytest
from scipy.fft import rfft

from src.foundation import cardiac_rate, cardiac_transient


def test_fast_scalp_bursts_expose_a_rate_missed_by_low_frequency_voltage():
    rng = np.random.default_rng(109)
    hz = 250.
    time = np.arange(int(30 * hz)) / hz
    period = 60 / 97.
    phase = (time + .1 + period / 2) % period - period / 2
    burst = np.exp(-.5 * (phase / .04) ** 2) * np.cos(2 * np.pi * 15. * phase)
    topography = rng.uniform(.8, 1.4, 32) * np.tile([1, -1], 16)
    slow = 5 * np.sin(2 * np.pi * .9 * time)
    eeg = slow[:, None] + burst[:, None] * topography + rng.normal(0, .10, (len(time), 32))

    voltage = cardiac_rate.cmx_eeg_rate_evidence(eeg, hz)
    assert cardiac_rate.consensus_rate(voltage, None) == pytest.approx(54, abs=2)
    for spatial in (False, True):
        transient = cardiac_transient.eeg_transient_rate_evidence(eeg, hz, spatial=spatial)
        assert transient.available
        assert cardiac_rate.consensus_rate(transient, None) == pytest.approx(97, abs=2)
    rereferenced = cardiac_transient.eeg_transient_rate_evidence(eeg, hz, remove_common=True)
    assert cardiac_rate.consensus_rate(rereferenced, None) == pytest.approx(97, abs=2)


def test_common_mode_and_unobserved_channels_have_explicit_support():
    hz = 250
    time = np.arange(10 * hz) / hz
    common = (1 + np.sin(2 * np.pi * 1.5 * time)) * np.sin(2 * np.pi * 14 * time)
    eeg = np.repeat(common[:, None], 32, axis=1)
    valid = np.ones(eeg.shape, dtype=bool)
    valid[:, 4] = False
    a = cardiac_transient.eeg_transient_rate_evidence(eeg, hz, valid=valid)
    eeg[:, 4] = 1.e10 * np.sin(time * 100)
    b = cardiac_transient.eeg_transient_rate_evidence(eeg, hz, valid=valid)
    np.testing.assert_array_equal(a.scores, b.scores)
    assert b.quality[cardiac_rate.QUALITY_NAMES.index("usable_channel_fraction")] == 31 / 32
    assert not cardiac_transient.eeg_transient_rate_evidence(eeg, hz, valid=valid, remove_common=True).available
    with pytest.raises(ValueError, match="32 CMx scalp"):
        cardiac_transient.eeg_transient_rate_evidence(np.zeros((2500, 33)), hz)
    with pytest.raises(ValueError, match="represent the 5–25 Hz"):
        cardiac_transient.eeg_transient_rate_evidence(eeg, 40)


def test_shared_phase_control_replays_and_preserves_power_and_cross_spectra():
    waveforms = np.random.default_rng(58).normal(size=(511, 3))
    altered = cardiac_transient._fixed_phase_shuffle(waveforms)
    assert not np.allclose(waveforms, altered)
    np.testing.assert_array_equal(altered, cardiac_transient._fixed_phase_shuffle(waveforms))
    before, after = (rfft(x, axis=0) for x in (waveforms, altered))
    np.testing.assert_allclose(np.abs(before), np.abs(after), atol=1e-12)
    np.testing.assert_allclose(before * before[:, :1].conj(), after * after[:, :1].conj(), atol=1e-10)


def test_octave_scores_distinguish_both_roles_and_preserve_base_slots():
    grid = cardiac_rate.BPM_GRID
    lower, higher = (np.flatnonzero(grid == f).item() for f in (63, 126))
    scores = np.zeros((len(grid), len(cardiac_rate.SCORE_NAMES)))
    scores[lower, :3] = (.8, .9, .6)
    alone = cardiac_rate.RateEvidence(scores.copy(), np.zeros(len(cardiac_rate.QUALITY_NAMES)))
    roles = cardiac_transient.optical_harmonic_support(alone)
    np.testing.assert_array_equal(roles, 0.)
    scores[higher, :3] = (.6, .5, .4)
    paired = cardiac_rate.RateEvidence(scores, alone.quality)
    roles = cardiac_transient.optical_harmonic_support(paired)
    assert roles[lower, 0] == pytest.approx(np.sqrt(.8 * .9 * .6))
    assert roles[higher, 1] == pytest.approx(np.sqrt(.6 * .5 * .8))
    assert roles[lower, 1] == roles[higher, 0] == 0.
    revised = cardiac_transient.optical_harmonic_rate_evidence(paired, 10)
    np.testing.assert_array_equal(revised.scores[:, :3], paired.scores[:, :3])
    np.testing.assert_array_equal(revised.scores[:, 3:], roles)
    np.testing.assert_array_equal(revised.quality, paired.quality)


def test_real_waveform_single_optical_frequency_does_not_create_an_octave():
    hz = 10
    time = np.arange(30 * hz) / hz
    optical = np.broadcast_to(np.sin(2 * np.pi * 1.2 * time)[:, None, None], (len(time), 16, 2))
    raw = cardiac_rate.cmx_optical_rate_evidence(optical, hz)
    compared = cardiac_transient.optical_harmonic_rate_evidence(raw, hz)
    assert cardiac_rate.consensus_rate(None, raw) == pytest.approx(72, abs=2)
    assert cardiac_rate.consensus_rate(None, compared) == pytest.approx(72, abs=2)
    assert compared.scores[np.flatnonzero(cardiac_rate.BPM_GRID == 144).item(), 4] < .05
    missing = cardiac_rate.cmx_optical_rate_evidence(optical, hz, valid=np.zeros(optical.shape, bool))
    assert not cardiac_transient.optical_harmonic_rate_evidence(missing, hz).available


def test_native_measured_harmonic_above_parent_grid_respects_optical_bandwidth():
    grid = cardiac_rate.BPM_GRID
    candidate = np.flatnonzero(grid == 116).item()
    at_boundary = np.flatnonzero(grid == 136).item()
    hz = 10
    time = np.arange(30 * hz) / hz
    phase = 2 * np.pi * (116 / 60) * time
    wave = np.sin(phase) + .65 * np.cos(2 * phase)
    absorbance = np.broadcast_to(wave[:, None, None], (len(wave), 16, 2)).copy()
    base = cardiac_rate.cmx_optical_rate_evidence(absorbance, hz)
    evidence_only = cardiac_transient.optical_harmonic_rate_evidence(base, hz)
    with_native = cardiac_transient.optical_harmonic_rate_evidence(base, hz, absorbance=absorbance)
    assert with_native.scores[candidate, 3] > evidence_only.scores[candidate, 3]
    assert with_native.scores[at_boundary, 3] == evidence_only.scores[at_boundary, 3]
    assert cardiac_rate.consensus_rate(None, with_native) == pytest.approx(116, abs=2)

    valid = np.ones(absorbance.shape, dtype=bool)
    valid[:, -1] = False
    before = cardiac_transient.optical_harmonic_rate_evidence(base, hz, absorbance=absorbance, valid=valid)
    absorbance[:, -1, :] = 1e8 * np.sin(time * 100)[:, None]
    after = cardiac_transient.optical_harmonic_rate_evidence(base, hz, absorbance=absorbance, valid=valid)
    np.testing.assert_array_equal(before.scores, after.scores)
