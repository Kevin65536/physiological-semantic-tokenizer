import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from src.foundation.hb_binned_shapes import pack4, unpack4
from src.foundation.hb_color_completion import CompletionReadout, fit_readout, normalize_bins


def test_normalization_independent_per_clip_and_constant():
    x = np.arange(12.).reshape(2, 6)
    np.testing.assert_allclose(normalize_bins(x), normalize_bins(x * 2. + 120.))
    np.testing.assert_array_equal(normalize_bins(np.full((2, 6), .1)), np.zeros((2, 6)))
    with pytest.raises(ValueError, match='six finite'):
        normalize_bins(np.zeros(12))


@pytest.mark.parametrize('width', [6, 12])
def test_planted_visible_predicts_omitted_shape_and_receiver_replays(width):
    rng = np.random.default_rng(461)
    x = normalize_bins(rng.normal(size=(384, width // 6, 6))).reshape(384, width)
    y = -x[:, :6]
    people = np.repeat(np.arange(8), 48)
    with threadpool_limits(limits=1):
        fitted = fit_readout(x[:288], y[:288], people[:288])
    restored = CompletionReadout.from_arrays(fitted.arrays())
    assert np.square(fitted.predict(x[288:]) - y[288:]).mean() < .002
    for mode in ('predictive', 'visible'):
        ids = fitted.encode(x[288:], mode)
        received = unpack4(pack4(ids), len(ids))
        np.testing.assert_array_equal(fitted.decode(ids, mode), restored.decode(received, mode))
    assert np.square(restored.decode(received, 'visible')[:, 1] - y[288:]).mean() < 1.
    with pytest.raises(ValueError, match='4-bit'):
        fitted.decode(np.array([16]), 'predictive')
