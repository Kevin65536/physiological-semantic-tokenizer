from pathlib import Path
import sys

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
import yaml

from src.foundation import hb_budget_codec as budget


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import open_codec_budget_v1 as runner


def test_dct_and_time_permutation_preserve_dc_scale_and_exact_projection_geometry():
    rng = np.random.default_rng(120)
    ordered = budget.temporal_basis(60, 4)
    permuted = budget.temporal_basis(60, 4, rng.permutation(60))
    for basis in (ordered, permuted, budget.temporal_basis(20, 16)):
        np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=4e-7)
        np.testing.assert_allclose(basis[:, 0], np.sqrt(1 / len(basis)), atol=1e-7)
    assert not np.allclose(ordered[:, 1:], permuted[:, 1:])
    sample = rng.normal(size=(7, 60, 2))
    centroids = rng.normal(size=(4, 8))
    waveform = budget.expand(centroids, ordered)
    full_dist = np.square(sample[:, None] - waveform).sum((2, 3))
    coefficient_dist = np.square(budget.project(sample, ordered)[:, None] - centroids).sum(2)
    residual_norm = np.square(sample - budget.expand(budget.project(sample, ordered), ordered)).sum((1, 2))
    np.testing.assert_allclose(full_dist - coefficient_dist, np.broadcast_to(residual_norm[:, None], full_dist.shape),
                               atol=2e-5)


def test_same_rate_budgeted_codebooks_recover_planted_smooth_trajectories():
    rng = np.random.default_rng(23)
    based = budget.temporal_basis(60, 4)
    weights = rng.uniform(0.5, 2, size=720).astype(np.float32)
    values = budget.expand(rng.normal(size=(720, 8)).astype(np.float32), based)
    values += rng.normal(scale=0.02, size=values.shape).astype(np.float32)
    args = values[:600], weights[:600], np.zeros(2, dtype=np.float32), np.ones(2, dtype=np.float32), 1301, 20
    with threadpool_limits(limits=1):
        ordered, _ = budget.BudgetHBCodec.fit(*args)
        permuted, _ = budget.BudgetHBCodec.fit(*args, ordering=rng.permutation(60))
    losses = []
    for model in (ordered, permuted):
        ids = model.encode(values[600:])
        assert model.coarse.size + model.fine.size == 640
        assert ids.shape == (120, 4) and ids.dtype == np.uint8
        assert ids[:, 0].max() < 64 and ids[:, 1:].max() < 4
        estimates = model.decode(ids)
        assert estimates["full"].shape == values[600:].shape
        losses.append(np.square(estimates["full"] - values[600:]).mean())
    assert losses[0] < 0.65 * losses[1]


def test_budget_contract_rejects_count_and_scope_drift():
    cfg = yaml.safe_load(runner.CONFIG.read_text())
    runner.validate(cfg)
    cfg["arms"]["ordered_budget"]["coefficients"] += 1
    with pytest.raises(ValueError, match="coefficient and bit"):
        runner.validate(cfg)
    cfg["arms"]["ordered_budget"]["coefficients"] -= 1
    cfg["scope"]["score"] = "test"
    with pytest.raises(ValueError, match="unexpected public Hb budget contract"):
        runner.validate(cfg)
