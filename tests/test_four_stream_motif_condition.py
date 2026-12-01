from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_four_stream_motif_condition as run


def test_same_clock_separation_and_same_record_conditions_for_eeg_replacements():
    run.validate()
    meta = pd.DataFrame(dict(subject=["a"] * 4 + ["b"], record=["r"] * 5,
                             condition=["MA", "MA", "MA", "BL", "MA"],
                             eeg_start=[0, 40, 80, 125, 145], hb_start=[0, 25, 80, 125, 145]))
    actual = run.donor_pool(meta)
    np.testing.assert_array_equal(actual[0], [2])
    np.testing.assert_array_equal(actual[1], [2])
    assert not len(actual[3])
    assert not len(actual[4])


def test_f3_theta_db_and_measured_bichromophore_trend_dimensions():
    wave = torch.sin(torch.arange(400) * (2 * torch.pi * 6 / 200)).repeat(2, 3, 15, 1)
    wave[:, 0, 4] *= 2
    hb = torch.arange(300 * 2, dtype=torch.float32).reshape(1, 15, 40).repeat(2, 1, 1)
    response, features, colors = run.materialize(wave, hb)
    np.testing.assert_allclose(response[:, 0, 4], 20 * np.log10(2), rtol=0, atol=2e-6)
    np.testing.assert_allclose(response[:, 1:], 0, atol=1e-6)
    assert features.shape == (2, 8, 14)
    assert colors.shape == (2, 15, 20, 2)


def test_fixed_hb_state_true_response_beats_complete_controls_and_phase_only_does_not():
    result = run.synthetic()
    assert result["planted_theta"]["advanced"]
    assert not result["phase_only_no_pairing"]["advanced"]
