from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_four_stream_decoder_alpha as run


BANDS = [[1, 4], [4, 8], [8, 13], [13, 30], [30, 45]]
SPEC = {"min_events_per_record": 3, "degenerate_record_variance": 1e-8}


def test_fixed_alpha_voltage_gain_keeps_phase_and_branch_cross_energy():
    time = torch.arange(6000, dtype=torch.float64) / 200
    wave = (3 * torch.sin(2 * torch.pi * 10 * time)).reshape(1, 1, 15, 400).expand(2, 4, 15, 400)
    gain = np.ones((4, 5))
    gain[:, 2] = 2.0
    s = run.apply_gains(.4 * wave, gain, BANDS)
    o = run.apply_gains(.6 * wave, gain, BANDS)
    torch.testing.assert_close(s + o, 2 * wave, atol=1e-6, rtol=1e-6)
    phase, cross = run.alpha_cross_phase({"sum": s + o, "S": s, "O": o}, wave, torch.ones(2, 4))
    np.testing.assert_allclose(phase, 1.0, atol=1e-6)
    assert np.min(cross) > 0


def test_centered_scores_ignore_site_bias_and_keep_unscorable_records():
    metadata = pd.DataFrame({"subject": ["a"] * 8, "record": ["ordinary"] * 3 + ["flat"] * 3 + ["short"] * 2})
    truth = np.repeat(np.array([1, 2, 4, 5, 5, 5, 5, 6])[:, None, None], 4, axis=1).repeat(15, axis=2)
    pred = truth + np.arange(4)[None, :, None] + 20
    r = run.score_records(pred, truth, metadata, np.ones(4), SPEC).set_index("record")
    assert r.loc["ordinary", "corr"] == 1
    np.testing.assert_allclose(r.loc["ordinary", "centered_nmse"], 0.0, atol=1e-25)
    assert r.loc["flat", "status"] == "degenerate_centered_variance"
    assert r.loc["short", "status"] == "too_few_events"
