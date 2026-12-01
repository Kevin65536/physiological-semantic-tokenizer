import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from src.foundation import hb_trajectory_codec as codec

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_open_hb_shape as runner


def test_equal_rate_hard_lookup_and_affine_reconstruction():
    rng = np.random.default_rng(871)
    coefficients = rng.normal(size=(640, 2, 2)).astype(np.float32)
    values = codec.affine_basis() @ coefficients
    values += 0.01 * rng.normal(size=values.shape).astype(np.float32)
    np.testing.assert_allclose(codec.affine_basis().T @ codec.affine_basis(), np.eye(2), atol=1e-6)
    with threadpool_limits(limits=1):
        fits = {mode: codec.HBCodec.fit(values[:480], np.ones(480), mode, 17, 50)[0] for mode in codec.MODES}
    target = values[480:]
    score = {}
    for mode, model in fits.items():
        ids = model.encode(target)
        assert np.issubdtype(ids.dtype, np.unsignedinteger)
        reconstruction = model.decode(ids)
        shifted = runner.score_shapes(target, reconstruction["full"], model.scale)
        score[mode] = shifted["centered_nmse"].mean()
        if mode == "local":
            assert ids.shape == (len(target), 3) and ids.max() < 16
        else:
            assert ids.shape == (len(target), 4) and ids[:, 0].max() < 64 and ids[:, 1:].max() < 4
            np.testing.assert_allclose(reconstruction["full"] + model.location,
                                       reconstruction["coarse"] + reconstruction["residual"], atol=1e-7)
    assert score["affine_residual"] < score["local"]


def test_shape_weight_changes_only_centered_coarse_assignment_distance():
    rng = np.random.default_rng(27)
    first, second = rng.normal(size=(2, 6, codec.SAMPLES, codec.COLORS)).astype(np.float32)
    diff = first - second
    level = np.square(diff.mean(1)).mean()
    shape = np.square(diff - diff.mean(1, keepdims=True)).mean()
    a = codec.HBCodec.project(first, "shape_residual", shape_weight=3)
    b = codec.HBCodec.project(second, "shape_residual", shape_weight=3)
    np.testing.assert_allclose(np.square(a - b).mean(), level + 4 * shape, rtol=1e-6)
    np.testing.assert_allclose(codec.HBCodec.expand(a, "shape_residual", 3), first, atol=1e-6)


def test_phase_control_and_seed_alignment():
    rng = np.random.default_rng(4)
    begin = rng.integers(0, 64, size=(4000, 1, 1))
    ids = ((begin * 7 + np.arange(5)) % 64).astype(np.uint8)
    natural, permuted = runner.transition_measure(ids[:3000], ids[3000:], 64, runner.config()["evaluation"])
    assert natural.mean() > 4
    assert natural.mean() - permuted.mean() > 4

    a = np.arange(64 * 4, dtype=np.float32).reshape(64, 4)
    p = rng.permutation(64)
    layout = dict(location=np.zeros(2), scale=np.ones(2), local=np.zeros((4, 40)))
    reference = codec.HBCodec("affine_residual", coarse=a, **layout)
    candidate = codec.HBCodec("affine_residual", coarse=a[p], **layout)
    agree, distances, mapping = runner.family_agreement(reference, candidate, ids, p.argsort()[ids])
    np.testing.assert_array_equal(agree, 1.0)
    np.testing.assert_array_equal(mapping, p)
    np.testing.assert_allclose(distances, 0)


def test_source_guard_rejects_forbidden_split_before_signal_read():
    ledger = pd.DataFrame(dict(id=["a", "b"], task=["mental_arithmetic", "wg"],
                               dataset=list(runner.DATASETS.values()), subject=["01", "02"], split=["train", "train"]))
    runner.panel_scope(ledger, ledger, "train")
    with pytest.raises(ValueError, match="public training and validation"):
        runner.panel_scope(ledger, ledger, "protected")
    protected = ledger.assign(split=["train", "protected"])
    with pytest.raises(ValueError, match="unrecognized or overlapping"):
        runner.panel_scope(ledger, protected, "train")
    overlap = pd.concat([ledger, ledger.assign(split="validation")])
    with pytest.raises(ValueError, match="unrecognized or overlapping"):
        runner.panel_scope(ledger, overlap, "validation")
