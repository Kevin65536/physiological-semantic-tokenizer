import importlib
from pathlib import Path
import sys

import numpy as np
import pytest

from src.foundation import hb_short_codec as codec
from src.foundation.hb_budget_codec import BudgetHBCodec, temporal_basis


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
study = importlib.import_module("train_open_dlr_short_codec")


def test_exact_fixed_payload_for_each_mode():
    rng = np.random.default_rng(12)
    short = (rng.random((9, 8, 4)) * [64, 4, 4, 4]).astype(np.uint8)
    long = (rng.random((9, 17, 4)) * [64, 4, 4, 4]).astype(np.uint8)
    for i, mode in enumerate(codec.MODES):
        serialized = codec.pack(mode, short, long)
        assert serialized.shape == (9, 38)
        assert serialized.nbytes == 9 * 38
        assert (serialized[:, 0] >> 4 == i).all()
        name, shorter, longer = codec.unpack(serialized)
        assert mode == name
        np.testing.assert_array_equal(shorter, short)
        np.testing.assert_array_equal(longer, long)
    long[0, 0, 0] = 64
    with pytest.raises(ValueError, match="fixed-width"):
        codec.pack("same_source", short, long)
    serialized[0, 0] = 255
    with pytest.raises(ValueError, match="unknown or mixed"):
        codec.unpack(serialized)


def test_exact_same_source_predictor_and_matched_controls():
    rng = np.random.default_rng(21)
    source = rng.normal(size=(20, 8, 60, 2)).astype(np.float32)
    long_map = np.arange(17) % 8
    planted = rng.normal(size=(17, 2, 3))
    target = np.einsum("nlscf,lcf->nlsc", codec.predictors(source, long_map, "same_source"), planted)
    fit, test = np.arange(14), np.arange(14, 20)
    errors = {}
    for mode in codec.MODES:
        estimates = codec.fit_map(source[fit], target[fit], np.ones(len(fit)), long_map, mode, .001)
        assert estimates.shape == (17, 2, 3)
        predicted = codec.short_prediction(source[test], estimates, long_map, mode, None)
        errors[mode] = np.mean(np.square(predicted - target[test]))
    assert errors["same_source"] < .0001
    assert all(errors[mode] > 1 for mode in codec.MODES if mode != "same_source")


def test_target_uses_own_reference_and_open_right_edge():
    settings = study.configuration(study.CONFIG)
    t = np.arange(500) / 10.0
    values = np.ones((len(t), 25, 2)) * 8
    before, target = (t >= 14) & (t < 20), (t >= 20) & (t < 26)
    values[before] = 4
    values[target] = 2
    values[t >= 26] = np.nan
    mask = np.isfinite(values) & (values > 0)
    transform = np.broadcast_to(np.eye(2), (25, 2, 2))
    args = (t, values, mask, 20, (14, 26), transform, settings["measurement"]["maximum_abs_od"])
    arrays, status, available = study.make_clip(*args)
    assert status == "complete" and available == 25
    np.testing.assert_allclose(arrays, np.log(2))
    mask[np.flatnonzero(target)[-1], 8, 0] = False
    assert study.make_clip(*args) == (None, "common_optical_quality", 24)
    assert study.make_clip(t, values, mask, 20, (14, 25.9), transform, 1)[1] == "outside_native_block"


def test_decoder_uses_packet_only_and_short_interventions_are_exact():
    rng = np.random.default_rng(11)
    coarse, fine = temporal_basis(60, 4), temporal_basis(20, 16)
    book = BudgetHBCodec(np.zeros(2, np.float32), np.ones(2, np.float32), coarse, fine,
                         rng.normal(size=(64, 8)).astype(np.float32), np.zeros((4, 32), np.float32))
    values = rng.normal(size=(8, 8, 60, 2)).astype(np.float32)
    short_map = np.arange(17) % 8
    coefficients = np.zeros((17, 2, 3))
    coefficients[:, :, 0] = 2
    model = codec.ShortCodec("same_source", book, book, np.ones(2), np.ones(2), short_map, coefficients)
    long = values[:, short_map].copy()
    packet = model.encode(values, long)
    full, decoded, expected, residual = model.decode(packet.copy())
    changed_values = values.copy()
    values[:] = 0
    np.testing.assert_array_equal(model.decode(packet.copy())[0], full)
    np.testing.assert_allclose(expected, decoded[:, short_map] * 2)
    held_only, _, removed, held_residual = model.decode(packet, intervention="zero")
    np.testing.assert_allclose(removed, 0)
    np.testing.assert_allclose(full - held_only, expected)
    np.testing.assert_array_equal(held_residual, residual)
    switched, _, wrong_expected, _ = model.decode(packet, intervention="wrong")
    np.testing.assert_allclose(wrong_expected, decoded[:, (short_map + 4) % 8] * 2)
    assert not np.array_equal(switched, full)
    np.testing.assert_array_equal(model.encode(changed_values, long), packet)
