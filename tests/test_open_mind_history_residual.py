import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from fit_open_mind_history_residual import CONFIG, apply_correction, fit_correction, groups, history_fold, residual_fold


def test_registered_pair_and_control_names_survive_yaml_parsing():
    assert yaml.safe_load(CONFIG.read_text())["arms"] == ["true", "same_direction_donor", "opposite_side", "temporal_mean"]


def test_oof_correction_recovers_planted_source_and_ignores_external_targets():
    rng = np.random.default_rng(42)
    n = 192
    meta = pd.DataFrame(dict(subject=np.repeat(np.arange(8), 24), run=1, session=1, value=np.arange(n)%2))
    h = rng.normal(size=(n, 4))
    source = h[:, :2] + rng.normal(size=(n, 2))
    y = (h[:, 2] + 3*source[:, 1])[:, None, None]
    tr, held = np.arange(144), np.arange(144, n)
    for sub, val in groups(meta, tr):
        assert set(meta.subject.iloc[sub]).isdisjoint(meta.subject.iloc[val])
    base = history_fold(h, y, meta, tr, held, [.01, .1])
    damaged = y.copy()
    damaged[held] += 1000
    repeat = history_fold(h, damaged, meta, tr, held, [.01, .1])
    np.testing.assert_array_equal(repeat["baseline"], base["baseline"])
    np.testing.assert_array_equal(repeat["residual"], base["residual"])
    sx, vx, _, weights, _ = residual_fold(h, source, meta, base)
    scale, coefficients = fit_correction(sx, base["residual"], weights, .01)
    change = apply_correction(vx, scale, coefficients, (1,1))
    before = np.mean((base["baseline"]-y[held])**2)
    after = np.mean((base["baseline"]+change-y[held])**2)
    assert after < .05*before
    np.testing.assert_array_equal(base["baseline"]+0*change, base["baseline"])
