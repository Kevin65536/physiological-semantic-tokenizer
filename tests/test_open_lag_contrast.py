import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_open_lag_contrast as run


def test_contract_and_strict_relative_lag_support(tmp_path):
    cfg = run.read_config()
    seconds, hidden, indices = run.preceding.grid(cfg["support"])
    assert torch.all(seconds[indices] < seconds[hidden, None])
    assert seconds[hidden].tolist() == [5, 6, 7, 8]
    cfg["scope"]["splits"].append("test")
    path = tmp_path / "scope.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="guarded public"):
        run.read_config(path)


def test_blocks_report_partials_and_never_share_a_trial_or_clock_support():
    task = "wg"
    m = pd.DataFrame(dict(dataset=run.TASKS[task], task=task, split="train", subject="S1", record="R1", condition="c",
                          id=[str(i) for i in range(10)], eeg_start=[0, 29, 40, 80, 120, 160, 200, 240, 280, 320],
                          hb_start=[0, 30, 40, 80, 120, 160, 200, 240, 280, 320]))
    pairs, rejected = run.matched_blocks(m, task, 30, 3)
    assert set(rejected.id) == {"1", "9"}
    assert len(set(pairs[["a", "b"]].to_numpy().ravel())) == 8
    assert pairs.groupby("half").size().to_list() == [2, 2]
    for _, two in pairs.groupby("block"):
        np.testing.assert_array_equal(two[["a", "b"]].to_numpy(), two[["donor_a", "donor_b"]].to_numpy()[::-1])
        for clock in run.CLOCKS:
            assert np.min(np.diff(np.sort(m.loc[two[["a", "b"]].to_numpy().ravel(), clock]))) >= 30


def test_hb_future_changes_targets_and_not_input_or_persistence():
    cfg = run.read_config()
    wave = torch.randn(2, 4, 300, 2, generator=torch.Generator().manual_seed(7))
    future = wave.clone()
    future[:, :, 100:140] += 100
    a = run.optical_features(wave, cfg["support"])
    b = run.optical_features(future, cfg["support"])
    for key in ("visible", "hb_only", "persistence"):
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    torch.testing.assert_close(b["target"] - a["target"], torch.full_like(a["target"], 100))


def synthetic_scene(planted):
    gen = torch.Generator().manual_seed(629)
    cfg = run.read_config()
    training = dict(cfg["training"], batch=32, lr=.008, weight_decay=.0002)
    n = 240
    _, _, offsets = run.preceding.grid(cfg["support"])
    independent = torch.randn(n, 2, 30, 2, generator=gen)[:, :, offsets]
    state = torch.randn(n // 2, 1, 1, 1, 2, generator=gen).repeat_interleave(2, dim=0)
    features = independent + 2 * state
    z = torch.randn(n, 2, 5, generator=gen)
    noise = .12 * torch.randn(n, 2, 4, 1, generator=gen)
    common = 3 * state[:, :, :, 0, :1]
    trial = common + noise
    if planted:
        trial = trial + .9 * independent[:, :, :, 2, :1] - .4 * independent[:, :, :, 3, :1]
    target = run.difference(trial)
    blocks = np.arange(n) ^ 1
    meta = pd.DataFrame({"subject": np.repeat(np.arange(12), 20)})
    fields = dict(visible=z, target=target, persistence=torch.zeros_like(target), paired=features,
                  hb_only=z[:, :, None, :, None].expand_as(features), donor_fit=features[blocks])
    return cfg, training, meta, fields


@pytest.mark.parametrize("planted", [True, False])
def test_training_distinguishes_trial_delay_from_a_shared_condition_distractor(planted):
    cfg, training, meta, data = synthetic_scene(planted)
    fit, held = np.arange(180), np.arange(180, len(meta))
    held_error = {}
    for arm in run.ARMS:
        torch.manual_seed(13)
        model = run.model_for(data, cfg)
        stats, _, epochs = run.train(model, data, meta, training, 13, arm, fit, held, [5, 20, 45])
        state = min(epochs, key=lambda row: row["held"])
        held_error[arm] = state["held"]
        if arm == "paired":
            with torch.inference_mode():
                x, source = data["visible"][held], data[arm][held]
                predicted = run.predict_delta(model, x, source, stats)
                torch.testing.assert_close(predicted, -run.predict_delta(model, x.flip(1), source.flip(1), stats))
                changed = source.clone()
                changed[:, :, :, 2] = data["donor_fit"][held, :, :, 2]
                intervened = run.predict_delta(model, x, changed, stats)
                if planted:
                    target = data["target"][held] / stats["scale"]
                    assert (intervened - target).square().mean() > (predicted - target).square().mean() + .5
    baseline = run.nmse(data["persistence"][held], data["target"][held], run.rescale(data["target"][fit])).mean().item()
    if planted:
        assert held_error["paired"] < .25
        assert min(held_error["donor_fit"], held_error["hb_only"]) - held_error["paired"] > .50
    else:
        assert min(held_error.values()) > baseline - .05
