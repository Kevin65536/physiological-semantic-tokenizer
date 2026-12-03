import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))

import train_four_stream_shared_task_reader as shared


def test_two_tasks_share_reader_tensor_storage_and_gradients():
    _, _, old = shared.contract()
    model = shared.SharedTasks(old, "fresh_no_cross", 1201)
    common, heads = shared.parameter_groups(model)
    panel = (None, np.zeros((2, 4, 4, 15), dtype=np.uint16), torch.zeros(2, 2, 4, 2),
             [[torch.randn(1, 128) for _ in range(2)] for _ in range(2)], None)
    for task in shared.TASKS:
        logits = model(task, panel, np.array([0, 1]))
        loss = shared.full.task_loss(logits, torch.tensor([0, 1]))
        assert set(shared.gradient_check(loss, common)) == set(common)
    assert heads["mental_arithmetic"] is not heads["wg"]


def test_joint_task_draws_equalize_exposure_and_are_reproducible():
    first = pd.DataFrame(dict(subject=["a", "a", "b", "b"], condition=["BL", "MA"]*2))
    second = pd.DataFrame(dict(subject=["c", "c", "d", "d", "e", "e"], condition=["BL", "WG"]*3))
    fits = dict(zip(shared.TASKS, (first, second), strict=True))
    a, b = [shared.draw_counts(fits, 1201, 8) for _ in range(2)]
    assert all(len(a[task]) == 4 and (a[task] == b[task]).all() for task in shared.TASKS)
