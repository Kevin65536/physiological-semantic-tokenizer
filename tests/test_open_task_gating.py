from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import fit_open_task_gating as gating


def test_outage_reliability_cannot_use_hidden_attributes_or_held_labels():
    cfg, upstream = gating.configuration(gating.DEFAULT)
    n = 32
    held, train = np.arange(24, n), np.arange(24)
    labels = np.tile([0, 1], n // 2)
    meta = pd.DataFrame(dict(subject=np.repeat(np.arange(8), 4), split=["train"] * 24 + ["validation"] * 8))
    rng = np.random.default_rng(52)
    values = rng.standard_normal((n, 2, 4, 15, 8))
    before, novelty, _ = gating.score_experts(meta, values, labels, train, held, upstream, cfg)
    other = values.copy()
    other[held, 1] += 100
    remapped = labels.copy()
    remapped[held] = 1 - remapped[held]
    after, new_novelty, _ = gating.score_experts(meta, other, remapped, train, held, upstream, cfg)
    np.testing.assert_allclose(before["eeg"], after["eeg"])
    np.testing.assert_allclose(novelty["eeg"], new_novelty["eeg"])
    assert np.max(np.abs(before["full"] - after["full"])) > .01
    with pytest.raises(ValueError, match="held participant"):
        gating.score_experts(meta, values, labels, train, np.r_[held, train[0]], upstream, cfg)


def test_gate_mixtures_are_probabilities_and_favor_the_predictive_expert():
    label = np.tile([0, 1], 60)
    rng = np.random.default_rng(2)
    scores = np.column_stack((rng.normal(size=len(label)), 2 * label - 1))
    novelty = rng.normal(size=scores.shape)
    fit = gating.fit_gate(scores, novelty, label, np.repeat(1 / len(label), len(label)), .005, .01)
    output, weight = gating.apply_gate(fit, scores, novelty)
    assert all(((values > 0) & (values < 1)).all() for values in output.values())
    assert all(np.allclose(view.sum(axis=1), 1) for view in weight.values())
    assert weight["reliability"][:, 1].mean() > .6
    assert gating.log_loss(output["reliability"], label).mean() < gating.log_loss(output["equal"], label).mean()
