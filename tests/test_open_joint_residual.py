from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import fit_open_joint_residual as trial


def test_zero_gain_preserves_the_anchor_and_keeps_negative_routes_unselected():
    cfg, _ = trial.contract(trial.DEFAULT)
    meta = pd.DataFrame(dict(subject=["A", "B", "C"]))
    estimates = np.ones((3, 3, 32))
    controls = {arm: np.ones((4, 3, 3, 32)) for arm in trial.SOURCES}
    records = trial.scores("toy", "eeg", 0, meta, 0,
                           (estimates, np.zeros_like(estimates), np.ones(32), controls, np.arange(3)), cfg)
    data = pd.DataFrame(records)
    zero = data.loc[data.gain.eq(0)]
    np.testing.assert_array_equal(zero.candidate, zero.baseline)
    assert zero.reduction.eq(0).all()
    settings, eligible, retained = trial.choose(data, cfg)
    assert not eligible and retained["gain"] == settings["paired"]["gain"] == 0


def test_nested_anchor_is_finite_and_isolated_by_subject():
    torch.set_num_threads(1)
    config, parent = trial.contract(trial.DEFAULT)
    n = 48
    meta = pd.DataFrame(dict(subject=np.repeat(np.arange(12), 4), split=["train"] * n,
                            donor_index=np.arange(n).reshape(12, 4)[:, [1, 0, 3, 2]].reshape(-1)))
    values = torch.randn(n, 2, 15, 32)
    support = trial.mask_support(values, meta, 0, 0, parent)
    fit, held = np.arange(32), np.arange(32, n)
    result = trial.correction_estimates(values, meta, support, fit, held, 0, config, parent)
    assert set(result[3]) == set(trial.SOURCES)
    assert np.isfinite(result[0]).all()
    assert all(np.isfinite(v).all() for v in result[3].values())
    with pytest.raises(ValueError, match="held-person"):
        trial.correction_estimates(values, meta, support, fit, np.r_[held, 0], 0, config, parent)
