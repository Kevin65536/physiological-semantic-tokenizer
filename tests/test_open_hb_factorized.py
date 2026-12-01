import numpy as np
from threadpoolctl import threadpool_limits

from src.foundation.hb_factorized_codec import FactorizedHBCodec, factors


def test_hard_factorization_keeps_level_and_shape_codes_fixed_when_only_amplitude_grid_expands():
    rng = np.random.default_rng(817)
    phase = np.linspace(0, 1, 60, dtype=np.float32)[None, :, None]
    gain = rng.lognormal(0., 0.4, size=(800, 1, 2)).astype(np.float32)
    position = rng.normal(size=gain.shape).astype(np.float32)
    angle = rng.uniform(-np.pi, np.pi, size=gain.shape).astype(np.float32)
    training = position + gain * np.sin(phase * np.pi + angle)
    with threadpool_limits(limits=1):
        fit, evidence = FactorizedHBCodec.fit(training, np.ones(len(training)), np.ones(2, dtype=np.float32),
                                               [25, 60, 85, 99.5], 5, 4.0, 12, 60)
    held = position[:20] + 9 * gain[:20] * np.sin(phase * np.pi + angle[:20])
    ordinary, expanded = fit.encode(held, False), fit.encode(held, True)
    assert ordinary.shape == expanded.shape == (20, 4)
    assert ordinary.dtype == expanded.dtype == np.uint8
    assert np.max(expanded[:, [0, 3]]) < 16 and np.max(expanded[:, 1:3]) < 4
    np.testing.assert_array_equal(ordinary[:, [0, 3]], expanded[:, [0, 3]])
    np.testing.assert_allclose(fit.amplitude_grid(True)[:-1], fit.amplitude_grid(False)[:-1])
    np.testing.assert_allclose(np.square(fit.shapes).mean(1), 1.0, atol=1e-6)
    np.testing.assert_allclose(fit.shapes.mean(1), 0.0, atol=1e-6)
    target = factors(held, fit.floor)[1]
    low = factors(fit.decode(ordinary, False), fit.floor)[1]
    high = factors(fit.decode(expanded, True), fit.floor)[1]
    np.testing.assert_allclose(factors(fit.reconstruct(expanded, target), fit.floor)[1], target, atol=1e-5)
    assert np.mean(np.square(high - target)) < np.mean(np.square(low - target))
    assert set(evidence) == {"level", "shape"}
