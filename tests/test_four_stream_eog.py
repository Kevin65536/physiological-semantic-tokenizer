"""Native eye measurement scope and source-distinct statistical controls."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from score_four_stream_eog import eog_activity, joined_record, synthetic, validate


def test_wave_rms_uses_native_slot_support_and_color_order():
    validate()
    x = np.ones((2, 6000, 2))
    x[:, :, 0] *= 3
    x[:, :400, 1] *= 5
    results = eog_activity(x)
    assert results.shape == (2, 15, 2)
    np.testing.assert_allclose(results[..., 0], 20 * np.log10(3))
    np.testing.assert_allclose(results[:, 0, 1], 20 * np.log10(5))
    np.testing.assert_array_equal(results[:, 1:, 1], 0)


def test_native_eog_join_rejects_a_nontraining_record_before_reading_it():
    supplied = SimpleNamespace(samples=[dict(id="e", split="validation", task="wg", record="cnt_wg")])
    roster = pd.DataFrame(dict(subject=["p"], record=["cnt_wg"], id=["e"]))
    with pytest.raises(ValueError, match="cross"):
        list(joined_record(supplied, roster))


def test_synthetic_correlated_hb_and_only_eeg_outcomes():
    result = synthetic()
    assert result["status"] == "passed"
    assert all(row["passes"] for row in result["positive"] if row["method"] != "paired" and row["channel"] == "VEOG")
    assert not next(row["passes"] for row in result["eeg_only"] if row["channel"] == "VEOG" and row["method"] == "donor_input")
