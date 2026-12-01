import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_open_lag as run


def test_contract_fails_before_panel_for_out_of_scope_config(tmp_path):
    config = run.read_config()
    config["scope"]["splits"].append("test")
    path = tmp_path / "lag.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="registered public panel"):
        run.read_config(path)


def test_marked_hb_gap_cannot_change_features_reference_or_interpolant():
    support = run.read_config()["support"]
    gen = torch.Generator().manual_seed(123)
    hb = torch.randn(3, 4, 15, 40, generator=gen)
    masked = hb.clone()
    masked[:, :, 4:10] += 200
    a = run.optical_features(hb, support)
    b = run.optical_features(masked, support)
    for name in ("visible", "optical_source", "linear"):
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
    torch.testing.assert_close(b["target"] - a["target"], torch.full_like(a["target"], 200))
    assert a["target"].shape == (3, 12, 8)
    assert a["optical_source"].shape == (3, 6, 20)


def test_lag_clock_and_scramble_preserve_alternatives_without_padding():
    support = run.read_config()["support"]
    seconds, hidden, indices = run.grid(support)
    assert seconds[indices[0]].tolist() == [3, 2, 1, -1, -3, -5]
    assert seconds[indices[-1]].tolist() == [14, 13, 12, 10, 8, 6]
    wave = torch.zeros(2, 4, 30, 200)
    t = torch.arange(200) / 200
    wave[:, :, 6] = torch.sin(2 * torch.pi * 10 * t)
    source = run.eeg_lag_features(wave.reshape(2, 4, 15, 400), support)
    assert source.shape == (2, int(hidden.sum()), 6, 20)
    assert source[0, 0, 2, 1] > -8
    assert source[0, 0, 3, 1] < -150
    s = run.scramble_lags(source, ["same_shape/a", "same_shape/b"], 1)
    assert not torch.equal(s, source)
    torch.testing.assert_close(s.sort(dim=2).values, source.sort(dim=2).values)
    torch.testing.assert_close(s[0], run.scramble_lags(source[:1], ["same_shape/a"], 1)[0])


def test_fully_fitted_distributed_lag_recovers_planted_signal_in_held_people():
    cfg = run.read_config()
    fit = dict(cfg["training"], batch=32, lr=.008, weight_decay=.0003)
    gen = torch.Generator().manual_seed(131)
    rows = 240
    _, _, idx = run.grid(cfg["support"])
    source = torch.randn(rows, 30, 2, generator=gen)[:, idx]
    target = .9 * source[:, :, 3, :1] - .4 * source[:, :, 4, :1]
    noise = .025 * torch.randn(target.shape, generator=gen)
    donors = np.arange(rows).reshape(-1, 20)[:, np.r_[10:20, 0:10]].ravel()
    meta = pd.DataFrame({"subject": np.repeat(np.arange(12), 20)})
    data = dict(visible=torch.zeros(rows, 4), target=target + noise, linear=torch.zeros_like(target), paired=source,
                scrambled=run.scramble_lags(source, [str(i) for i in range(rows)], 23), donor_fit=source[donors],
                hb_only=torch.zeros_like(source))
    fit_rows, held_rows = np.arange(180), np.arange(180, rows)
    stats_and_models = {}
    for arm in ("paired", "scrambled", "hb_only"):
        torch.manual_seed(23)
        model = run.model_for(data, arm, cfg)
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        stats, _, curve = run.train(model, data, meta, fit, 23, arm, fit_rows, held_rows, [8, 20, 40])
        assert len({sum(p.numel() for p in m.parameters()) for _, m, _ in stats_and_models.values()}
                   | {sum(p.numel() for p in model.parameters())}) == 1
        if arm == "paired":
            assert all(not torch.equal(value, before[name]) for name, value in model.named_parameters()
                       if not name.endswith("optical.0.weight"))
        stats_and_models[arm] = stats, model, curve[-1]["held"]
    stats, model, paired_nmse = stats_and_models["paired"]
    assert paired_nmse < 0.09
    assert stats_and_models["scrambled"][-1] > paired_nmse + .25
    assert stats_and_models["hb_only"][-1] > paired_nmse + .5
    response = run.weights_response(model, data, held_rows, stats, "paired")
    swaps = ((response["lag_swaps"] - data["target"][held_rows, None].numpy()) ** 2).mean((0, 2, 3))
    assert swaps.argmax() == 3
    assert ((response["paired_donor"] - data["target"][held_rows].numpy()) ** 2).mean() > 0.7
