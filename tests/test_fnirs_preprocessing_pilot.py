import numpy as np
import pytest
from scipy.stats import wasserstein_distance

from experiments.scripts.fnirs_preprocessing_pilot import config, convert, distances, features, holm, summarize


def test_optical_units_and_features():
    c = config()
    t = np.arange(500)/10
    wave = np.sin(2*np.pi*.1*t)
    hb = np.stack([2*wave, -wave], axis=-1)[:,None]
    od = hb @ np.array(c['extinction']).T * (np.log(10)*18e-6)
    np.testing.assert_allclose(convert(od,c), hb, atol=1e-12)
    np.testing.assert_allclose(features(hb)[0,:3], [-1,1,1], atol=1e-12)
    with pytest.raises(ValueError):
        features(hb[:100])


def test_paired_stats():
    c = config()
    a = np.random.default_rng(102).normal(size=(4,8,3))
    assert distances(a,1)[0,0] == pytest.approx(wasserstein_distance(a[0,:,0],a[1,:,0]))
    np.testing.assert_allclose(holm(np.array([.04,.01,.02])),[.04,.03,.04])
    out = summarize(a,a+1,c)
    assert out['holm'][0] < .05
    assert out['holm'][-1] == 1


def test_amplitude_diagnostic_holds_units_fixed():
    from experiments.scripts.fnirs_preprocessing_pilot import amplitude_diagnostic

    row = dict(dataset='eeg_fnirs_single_trial', baseline=[0, 0, 0, .01, .02],
               mbll_only=[0, 0, 0, 1., 2.], candidate=[0, 0, 0, .5, 2.])
    result = amplitude_diagnostic([row])
    assert result['median_sd_ratio'] == [.5, 1.]
    assert result['non_ties'] == [1, 0]
