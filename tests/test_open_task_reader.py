from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_open_task_reader as task


def test_capacity_and_complete_modality_outage():
    features = torch.randn(4, 2, 4, 15, 8)
    late, cross = (task.model_for(arm, 6, 712) for arm in ("late_full", "cross_full"))
    assert {k: p.shape for k, p in late.named_parameters()} == {k: p.shape for k, p in cross.named_parameters()}
    full, eeg, hb = (task.ordinary_view(v, len(features)) for v in task.VIEWS)
    neither = torch.zeros_like(full)
    for model in (late, cross):
        assert torch.equal(model(features, neither), torch.zeros(len(features), 2))
        for absent, view in ((0, hb), (1, eeg)):
            tampered = features.clone()
            tampered[:, absent] = torch.nan
            torch.testing.assert_close(model(tampered, view), model(features, view))
    for view in (eeg, hb):
        torch.testing.assert_close(late(features, view), cross(features, view))
    torch.testing.assert_close(late(features, full),
                               late(features, eeg) + late(features, hb) - late.head.bias)
    assert not torch.allclose(cross(features, full), late(features, full))


def test_synthetic_fit_resumes_and_excludes_held_person_from_scale(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    cfg = task.read_config(task.DEFAULT)
    monkeypatch.setattr(task, "OUTPUT", tmp_path)
    cfg["training"].update(width=4, batch=4)
    n = 12
    man = pd.DataFrame(dict(task="mental_arithmetic", dataset="toy", subject=np.repeat([1, 2, 3], 4),
                            record="toy", event=np.arange(n), condition=np.tile(["BL", "MA"], n // 2),
                            id=[f"x{i}" for i in range(n)]))
    values = np.random.default_rng(73).normal(size=(n, 2, 4, 15, 8)).astype(np.float32)
    values[-4:] += 100
    fit, held = np.arange(8), np.arange(8, 12)
    y = torch.from_numpy(man.condition.eq("MA").to_numpy().astype(int))
    args = ("mental_arithmetic", "cross_dropout", 1201, cfg, {"synthetic": True}, man, values,
            y, fit, held, [1, 2], "fold_0")
    first = task.fit_job(*args)
    second = task.fit_job(*args)
    assert first == second and len(first) == 2 * 3 * 3
    saved = torch.load(next(tmp_path.glob("models/*/*/*/*/checkpoint.pt")), weights_only=True)
    np.testing.assert_allclose(saved["mean"].numpy(), values[fit].mean(0), atol=1e-7)
    assert set(saved["signature"]["fit"]).isdisjoint(saved["signature"]["held"])


def test_task_ledger_rejects_test_before_feature_reads():
    ledger = pd.DataFrame({"split": ["train", "validation", "test"]})
    with pytest.raises(ValueError, match="public task event ledger"):
        task.admitted(ledger)
