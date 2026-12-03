from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_four_stream_hb_spatial_specificity as run


def test_balanced_sensors_and_global_conditional_arms_have_equal_width():
    t = np.arange(15.)[None, None, :, None]
    sites = np.asarray([2., 4., 6., 8.])[None, :, None, None]
    measured = np.repeat(t * sites, 2, axis=-1)
    designs = run.terms(measured)
    assert designs["near_pair"].shape == designs["far_pair"].shape == (1, 13, 6)
    assert designs["global_near"].shape == designs["global_rival"].shape == (1, 13, 12)
    np.testing.assert_array_equal(designs["near_pair"], (designs["near_left"] + designs["mirror"]) / 2)
    np.testing.assert_array_equal(designs["global_near"][..., :6], designs["global_rival"][..., :6])
    np.testing.assert_array_equal(designs["global_near"][..., 6:], designs["near_left"])


def test_mirror_similarity_does_not_negate_regional_effect():
    rows = {
        "subject": [f"s{i}" for i in range(4)],
        "status": ["scored"] * 4,
        **{name: np.full(4, 2.) for name in run.METHODS},
    }
    rows["near_left"] = rows["mirror"] = rows["near_pair"] = np.ones(4)
    result, _ = run.claim_scores(pd.DataFrame(rows), people_count=4)
    assert result["regional"]
    assert not result["left_unique"]
    assert not result["conditional"]


def test_source_blind_anchor_is_stable_over_event_order():
    names = [f"verified_event_{i}" for i in range(40)]
    forward = {name: run.independent_anchor(name) for name in names}
    reverse = {name: run.independent_anchor(name) for name in reversed(names)}
    assert forward == reverse
    assert set(forward.values()) == set(run.STARTS)
