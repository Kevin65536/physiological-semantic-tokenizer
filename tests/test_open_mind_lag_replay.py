import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from replay_open_mind_lag_state import interventions
from src.foundation.mind_direction import LagReadout


def test_state_clamp_preserves_the_trial_baseline_and_timing():
    torch.manual_seed(100)
    model = LagReadout(2, 3, 2, width=4, bands=2).eval()
    eeg = torch.randn(4, 3, 2, 200)
    h = torch.randn(4, 3)
    delays = (torch.arange(6)[:, None] + 4 - torch.arange(3)[None]).float().expand(4, -1, -1).clone()
    delays[-1, :, 0] += .2
    context = torch.ones(4)
    with torch.inference_mode():
        out = interventions(model, eeg, h, delays, context)
        expected = model.lag_weights(context.expand(4, -1), delays)
        torch.testing.assert_close(out["fixed_state"][1], expected)
        torch.testing.assert_close(out["paired"][0], model(eeg, h, delays))
        assert not torch.allclose(out["fixed_state"][1], out["paired"][1])
        # Zeroing only the EEG readout makes all predictions revert to each trial's own history.
        model.source_out.weight.zero_()
        out = interventions(model, eeg, h, delays, context)
        baseline = model(eeg, h, delays, source_available=False)
        for pred, _ in out.values():
            torch.testing.assert_close(pred, baseline)
