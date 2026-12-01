"""Example selection uses the held-person margin on the full declared denominator."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from audit_four_stream_examples import choose_cases


def test_example_selection_and_full_admitted_denominator():
    size = 24
    meta = pd.DataFrame(dict(
        id=[f"event_{i}" for i in range(size)], condition=["WG", "BL"] * (size // 2),
        subject=np.repeat(["first", "second", "third"], 8), record="cnt_wg",
        split=["train"] * 8 + ["validation"] * 16, task="wg",
    ))
    scores = meta.iloc[8:].copy()
    scores["scope"] = "people"
    scores["method"] = "pooled_reader"
    scores["score_WG"] = 0.5
    scores["score_BL"] = 0.5
    scores.loc[18, "score_BL"] = 1.4   # true class is WG
    scores.loc[22, "score_WG"] = -0.1  # smaller error on a different event
    picked = choose_cases(scores, meta, "pooled_reader", "wg", np.random.default_rng(61201))
    assert [key for key, *_ in picked] == ["fixed", "random", "worst"]
    assert picked[0][1] == 8
    assert picked[-1][1] == 18
    assert len({x[1] for x in picked}) == 3
    assert {x[-1] for x in picked} == {16}
    with pytest.raises(ValueError, match="admitted held-person population"):
        choose_cases(scores.iloc[1:], meta, "pooled_reader", "wg", np.random.default_rng(61201))
