import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "scripts"))

import score_four_stream_theta_deployment as runner
import score_four_stream_shared_theta_deployment as shared
import score_four_stream_theta_assignment_public as public_ids
from src.foundation.four_stream_centered_eeg_offset import CenteredEEGMarginOffset
from src.foundation.four_stream_theta_deployment import SharedThetaOffset, ThetaDecision


class Ordinary(nn.Module):
    def forward(self, codes, geometry):
        values = [sum(x.mean((1, 2, 3)) for x in pair) + geometry[:, mod].mean((1, 2))
                  for mod, pair in enumerate(codes)]
        return torch.stack([torch.stack((-x, x), dim=-1) for x in values], dim=1)


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.tasks = nn.ModuleDict({"mental_arithmetic": Ordinary(), "wg": Ordinary()})


def test_only_hard_ids_geometry_and_compact_state_preserve_exact_probabilities():
    rng = torch.Generator().manual_seed(10341)
    words = torch.randint(20, (8, 4, 4, 15), generator=rng)
    geometry = torch.randn(8, 2, 4, 2, generator=rng)
    books = torch.randn(4, 20, 128, generator=rng)
    maps = CenteredEEGMarginOffset(128, ("wg",), "eeg_theta_slots")
    maps.band.tasks["wg"].slope[..., 1:3, :].fill_(.05)
    maps.set_coefficients("wg", torch.linspace(.001, .03, 60))
    same = runner.restore_offset(128, "theta_teacher", dict(maps.named_buffers()), "cpu")
    reader = Baseline()
    left = ThetaDecision(reader, [list(books[:2]), list(books[2:])], maps, 2.)
    right = ThetaDecision(reader, [list(books[:2]), list(books[2:])], same, 2.)
    nominal_wg, _ = left.nominal("wg", words, geometry)
    nominal_ma, _ = left.nominal("mental_arithmetic", words, geometry)
    wg = left("wg", words, geometry)
    torch.testing.assert_close(wg[:, 1], nominal_wg[:, 1] / 2., rtol=0, atol=0)
    assert not torch.equal(wg[:, 0], nominal_wg[:, 0] / 2.)
    torch.testing.assert_close(left("mental_arithmetic", words, geometry), nominal_ma, rtol=0, atol=0)
    torch.testing.assert_close(wg.softmax(-1), right("wg", words, geometry).softmax(-1), rtol=0, atol=0)
    with pytest.raises(ValueError, match="native"):
        left("wg", words[:, :3], geometry)


def test_unfrozen_public_job_fails_before_loading_readers(monkeypatch):
    monkeypatch.setattr(runner.trainer.decision.a5, "read", lambda _path: {"jobs": [], "theta_jobs": []})
    with pytest.raises(ValueError, match="existing final freeze"):
        runner.frozen_job("theta_centered")


def test_shared_theta_changes_only_wg_eeg_margin_and_uses_frozen_ma_temperature():
    rng = torch.Generator().manual_seed(28201)
    words = torch.randint(20, (8, 4, 4, 15), generator=rng)
    geometry = torch.randn(8, 2, 4, 2, generator=rng)
    books = torch.randn(4, 20, 128, generator=rng)
    lookup = torch.randn(2, 4, 20, generator=rng)
    scale = torch.ones(4, 1)
    beta = torch.linspace(.001, .03, 60)
    residual = SharedThetaOffset(lookup, scale, beta, .4)
    left = shared.CalibratedThetaDecision(Baseline(), [list(books[:2]), list(books[2:])], residual, 2., 3.)
    nominal_wg, _ = left.nominal("wg", words, geometry)
    nominal_ma, _ = left.nominal("mental_arithmetic", words, geometry)
    actual_wg = left("wg", words, geometry)
    actual_ma = left("mental_arithmetic", words, geometry)
    torch.testing.assert_close(actual_wg[:, 1], nominal_wg[:, 1] / 2., rtol=0, atol=0)
    torch.testing.assert_close(actual_wg.mean(1).diff().flatten() - nominal_wg.mean(1).diff().flatten() / 2.,
                               residual.margin(words).float())
    torch.testing.assert_close(actual_ma, nominal_ma / 3., rtol=0, atol=0)
    torch.testing.assert_close(actual_ma.argmax(-1), nominal_ma.argmax(-1), rtol=0, atol=0)
    torch.testing.assert_close(residual.margin(words, kind="mean_only"), torch.zeros(8, dtype=torch.float64),
                               rtol=0, atol=0)


def test_public_id_provider_rejects_modified_freeze_before_measurement_read(tmp_path, monkeypatch):
    path = tmp_path / "final_freeze.json"
    path.write_text('{"theta_jobs": []}')
    monkeypatch.setattr(public_ids, "FREEZE", path)
    with pytest.raises(ValueError, match="single final freeze"):
        public_ids.load_frozen_measurements({"family": "shared_theta"}, {"theta_jobs": []}, "not-signed", None)
