import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))

import train_four_stream_decision as decision


BASELINE = {
    "loss": "split",
    "width": 8,
    "init": "fresh",
    "architecture": "fixed",
    "pairing": "matched",
}


def test_fused_task_loss_targets_the_same_decision_used_at_inference():
    scores = torch.tensor([[[5.0, 1.0], [0.0, 2.0]], [[3.0, 0.0], [0.0, 7.0]]])
    targets = torch.tensor([0, 1])
    split = decision.full.task_loss(scores, targets)
    fused = F.cross_entropy(scores.mean(1), targets)
    assert not torch.isclose(split, fused)
    torch.testing.assert_close(decision.task_loss(scores, targets, "split"), split)
    torch.testing.assert_close(decision.task_loss(scores, targets, "fused"), fused)
    torch.testing.assert_close(decision.task_loss(scores, targets, "fused_aux"), 0.9 * fused + 0.1 * split)


def test_shared_fixed_model_matches_a6_at_initialization_and_wide_keeps_shape():
    _, old = decision.full.read_config(decision.full.DEFAULT)
    generator = torch.Generator().manual_seed(42)
    panel = (
        None, np.zeros((2, 4, 4, 15), dtype=np.uint16), torch.zeros(2, 2, 4, 2),
        [[torch.randn((1, 128), generator=generator) for _ in "SO"] for _ in range(2)], None,
    )
    baseline = decision.make_model(old, BASELINE, 1201).eval()
    historical = decision.shared.SharedTasks(old, "fresh_cross", 1201).eval()
    wide = decision.make_model(old, dict(BASELINE, width=32), 1201).eval()
    baseline.check_sharing()
    wide.check_sharing()
    device_panel = decision.DevicePanel(panel, "cpu")
    rows = np.arange(2)
    for task in decision.shared.TASKS:
        with torch.inference_mode():
            scores = device_panel.scores(baseline, task, rows)
            torch.testing.assert_close(scores, historical(task, panel, rows), rtol=0, atol=0)
            assert device_panel.scores(wide, task, rows).shape == scores.shape
        assert all(proj.out_features == 32 for proj in wide.tasks[task].project)


def test_selected_control_inherits_common_task_design():
    wide = dict(BASELINE, width=32, loss="fused")
    arms = {"wide": wide, "gate": {"base": "selected", "architecture": "conditional"}}
    assert decision.resolve_arm(arms, "gate", "wide") == dict(wide, architecture="conditional")


def test_snapshots_keep_independent_codebooks_by_checkpoint():
    stored = {
        "branches.S.quantizer.codebook": torch.ones((2, 2)),
        "branches.O.quantizer.codebook": torch.full((2, 2), 2.0),
    }
    alpha = decision.eeg_books({"eeg": stored})
    stored["branches.S.quantizer.codebook"].fill_(3.0)
    stored["branches.O.quantizer.codebook"].fill_(4.0)
    waveform = decision.eeg_books({"eeg": stored})
    torch.testing.assert_close(alpha[0], torch.ones((2, 2)))
    torch.testing.assert_close(alpha[1], torch.full((2, 2), 2.0))
    assert all(not a.equal(w) for a, w in zip(alpha, waveform, strict=True))
