from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "scripts"))
import score_open_factorized_utility as candidate


def test_fold_scale_replays_existing_measured_coordinate():
    rng = np.random.default_rng(713)
    values = rng.normal(size=(100, 60, 2)).astype(np.float32) * np.array([1.0, 0.3], np.float32)
    weights = rng.uniform(.1, 1, len(values))
    model, _ = candidate.shape.codec.HBCodec.fit(values, weights, "local", 3, 20)
    np.testing.assert_array_equal(candidate.fit_scale(values, weights), model.scale)


def test_decoder_uses_hard_level_amplitude_and_shape_only():
    rng = np.random.default_rng(219)
    wave = rng.normal(size=(200, 60, 2)).astype(np.float32)
    weight = np.ones(len(wave))
    fit, _ = candidate.model.model.FactorizedHBCodec.fit(
        wave, weight, candidate.fit_scale(wave, weight), [25, 60, 85, 99.5], 5, 4.0, 120, 10,
    )
    indices, reconstruction = candidate.expand_codec(fit, wave)
    np.testing.assert_array_equal(fit.decode(indices.copy(), expanded=False), reconstruction)
    assert indices.max(axis=0).tolist() == [15, 3, 3, 15]
