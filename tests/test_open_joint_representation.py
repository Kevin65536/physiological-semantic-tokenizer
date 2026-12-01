from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_open_joint_representation as trial


def test_reconstruction_depends_on_the_visible_partner_through_the_paired_path_only():
    config, _ = trial.contract(trial.DEFAULT)
    inputs = torch.randn(3, 2, 15, 32)
    visible = trial.visibility(np.array([0, 1, 2]), config["masks"])
    paired = trial.fresh("paired", 3, 71)
    local = trial.fresh("self", 3, 71)
    assert {k: p.shape for k, p in paired.named_parameters()} == {k: p.shape for k, p in local.named_parameters()}
    assert not (~visible[:, 0] & ~visible[:, 1]).any()
    for model in (paired, local):
        hidden_tamper = inputs.masked_fill(~visible[..., None], torch.nan)
        torch.testing.assert_close(model(inputs, visible)[0], model(hidden_tamper, visible)[0])
    wrong = inputs.clone()
    wrong[:, 1] += 3
    before = paired(inputs, visible)[0]
    after = paired(inputs, visible, donor=wrong)[0]
    torch.testing.assert_close(before[:, 1], after[:, 1])
    assert not torch.allclose(before[:, 0], after[:, 0])
    torch.testing.assert_close(local(inputs, visible)[0], local(inputs, visible, donor=wrong)[0])


def test_masked_pretraining_uses_training_people_and_needs_no_task_labels(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    cfg, _ = trial.contract(trial.DEFAULT)
    monkeypatch.setattr(trial, "OUTPUT", tmp_path)
    n = 16
    meta = pd.DataFrame(dict(subject=np.repeat([1, 2, 3, 4], 4), id=[f"event{j}" for j in range(n)]))
    values = torch.randn(n, 2, 15, 32)
    values[12:] += 100
    args = ("mental_arithmetic", "paired", 71, "fold_0", cfg, {"synthetic": True},
            meta, values, np.arange(12), np.arange(12, n), [1, 2])
    first, *_ = trial.fit(*args)
    again, *_ = trial.fit(*args)
    assert first == again and len(first) == 8
    state = torch.load(next(tmp_path.glob("models/*/*/*/*/checkpoint.pt")), weights_only=True)
    torch.testing.assert_close(state["mean"], values[:12].mean((0, 2), keepdim=True))
    assert set(state["identity"]["held"]).isdisjoint(state["identity"]["fit"])
