from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import score_four_stream_physical_pairing as run


def test_prefix_support_and_both_measured_slopes(monkeypatch):
    run.validate()
    eeg = torch.randn(2, 4, 15, 400, generator=torch.Generator().manual_seed(61201))
    t = torch.arange(300) / 10
    hb = (t[:, None] * torch.tensor([2.0, -1.5])).flatten().reshape(1, 1, 15, 40)
    hb = hb.expand(2, 4, -1, -1).clone()
    x, y = run.attributes(eeg, hb)
    torch.testing.assert_close(y[1][0, 0], torch.tensor([[2.0, -1.5], [2.0, -1.5]]))

    def mock_encode(_, wave):
        assert not wave[:, :, run.SOURCE.stop:].any()
        context_sensitive = wave[..., :8] + wave.mean(dim=(-2, -1), keepdim=True)
        return [context_sensitive, -context_sensitive], [
            context_sensitive.argmax(-1), (-context_sensitive).argmax(-1)]

    monkeypatch.setattr(run, "view_codes", mock_encode)
    for modality, original in enumerate((eeg, hb)):
        perturbed = original.clone()
        perturbed[:, :, run.SOURCE.stop:] += 100 * torch.randn_like(perturbed[:, :, run.SOURCE.stop:])
        features, ids = run.token_source(None, original, modality)
        changed, changed_ids = run.token_source(None, perturbed, modality)
        torch.testing.assert_close(features, changed, atol=0, rtol=0)
        torch.testing.assert_close(ids, changed_ids, atol=0, rtol=0)
        assert features.shape == (2, 4, 4, 6)
    changed, _ = run.attributes(eeg, perturbed)
    torch.testing.assert_close(x[1][:, :, run.HISTORY], changed[1][:, :, run.HISTORY], atol=0, rtol=0)


def test_donor_must_preserve_both_clocks_and_split():
    m = pd.DataFrame(dict(
        id=["a", "b", "c", "d", "e"], donor=[1, 0, 3, 2, -1],
        dataset=["dataset"] * 5, task=["task"] * 5, record=["record"] * 5,
        split=["train", "train", "validation", "validation", "validation"],
        subject=["p1", "p1", "p2", "p2", "p2"], condition=["condition"] * 5,
        eeg_start=[0, 40, 20, 60, 70], hb_start=[30, 90, 70, 110, 140],
    ))
    np.testing.assert_array_equal(run.paired_ledger(m).id, ["a", "b", "c", "d"])
    m.loc[1, "hb_start"] = 40
    with pytest.raises(ValueError, match="overlaps"):
        run.paired_ledger(m)
    m.loc[1, "hb_start"] = 90
    m["donor"] = [2, 3, 0, 1, -1]
    with pytest.raises(ValueError, match="crosses"):
        run.paired_ledger(m)


def test_known_lag_and_paired_predictions():
    torch.set_num_threads(2)
    result = run.synthetic()
    assert result["lag_seconds"] == 4
    assert result["nmse"]["pair_pair"] < result["nmse"]["wrong_wrong"]
