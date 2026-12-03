from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_four_stream_hb_spatial_independent as work


def test_reduced_spatial_forecast_agrees_with_original_regional_arms():
    rng = np.random.default_rng(12)
    shapes = rng.normal(size=(5, 4, 15, 2))
    context = rng.normal(size=(5, 7, 20))
    planned = pd.DataFrame({"event_row": [0, 1], "anchor": [3, 9]})
    donors = {0: np.array([2, 4]), 1: np.array([3, 4])}
    inherited = work.c5.terms(shapes)
    reduced = work.source_pair_levels(shapes)
    for key in reduced:
        np.testing.assert_array_equal(inherited[key], reduced[key])
    frozen = {}
    for name in work.c5.MODELS:
        width = 20 if name == "history" else 20 + inherited[name].shape[-1]
        frozen[name] = dict(mean=np.zeros(width), sd=np.ones(width), coefficient=rng.normal(size=(width, 4)),
                            intercept=np.zeros(4))
    scale = np.ones(4)
    full = work.c5.predict(context, inherited, planned, donors, frozen, scale)
    local = work.predict(context, reduced, planned, donors, frozen, scale)
    order = [work.c5.METHODS.index(name) for name in work.METHODS]
    np.testing.assert_array_equal(local, full[:, order])


def test_parent_publication_and_frozen_training_fit_fail_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(work.fixed.expanded, "replication_contract", lambda p: ({"run": tmp_path / "parent"}, {}))
    with pytest.raises(FileNotFoundError, match="atomically published"):
        work.parent_ready()
    receipt = tmp_path / "parent" / "fits" / "joint_17" / "representation.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("{}")
    assert work.parent_ready() == receipt

    monkeypatch.setattr(work, "OUT", tmp_path / "new")
    monkeypatch.setattr(work.independent, "parent", lambda _: pytest.fail("opened data before a frozen training fit"))
    with pytest.raises(FileNotFoundError, match="frozen_fit"):
        work.run("validation")
