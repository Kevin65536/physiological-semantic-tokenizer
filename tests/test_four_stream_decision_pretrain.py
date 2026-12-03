import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.foundation.typed_span import TypedSpanReader


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import pretrain_four_stream_decision as run


class ContextualTokenizer:
    def __init__(self):
        def assign(value):
            return SimpleNamespace(quantized=value, hard_ids=value[..., 0].round().long())

        assign.initialized, assign.training = True, False
        self.branches = {branch: {"quantizer": assign} for branch in "SO"}

    def encode_continuous(self, raw):
        # Deliberately mix every input slot, so masking only the target ID fails.
        value = raw.mean(dim=-1) + raw.square().mean(dim=(1, 2), keepdim=False)[:, None]
        return {"S": value.unsqueeze(-1), "O": 2 * value.unsqueeze(-1)}


@pytest.mark.parametrize("modality,samples", [(0, 400), (1, 40)])
@pytest.mark.parametrize("family", ["span", "region", "whole"])
def test_hidden_samples_never_enter_contextual_assignments(modality, samples, family):
    generator = torch.Generator().manual_seed(65)
    raw = torch.rand(3, 4, 15, samples, generator=generator)
    xyz = torch.rand(3, 2, 4, 3, generator=generator)
    hidden = run.raw_mask({"xyz": xyz}, np.arange(3), 5, modality, family, 66)
    net = ContextualTokenizer()
    expected = run.masked_ids(net, raw, hidden, modality)
    changed = torch.where(hidden[..., None], raw + 100, raw)
    torch.testing.assert_close(run.masked_ids(net, changed, hidden, modality), expected)
    if family == "span":
        visible_changed = torch.where(hidden[..., None], raw, raw * 5)
        assert not torch.equal(run.masked_ids(net, visible_changed, hidden, modality), expected)


def test_pretrain_fold_and_common_donor_support():
    rows = []
    for task in run.a5.TASKS:
        for i in range(7):
            for j in range(2):
                row = len(rows)
                rows.append(dict(
                    id=str(row), task=task, dataset=task, subject=i, record="a", condition="c",
                    split="validation" if i == 6 else "train", donor=(row + 1 if j == 0 else row - 1),
                    eeg_start=45 * j, hb_start=45 * j,
                ))
    ledger = pd.DataFrame(rows)
    ledger.loc[[0, 1], "donor"] = -1
    cfg = run.contract()
    all_training, _, complete = run.training_events(ledger, False, 0)
    used, donors, monitor = run.training_events(ledger, True, 0)
    assert complete[run.a5.TASKS[0]] == {"eligible": 12, "admitted": 10, "people": 5}
    assert monitor[run.a5.TASKS[1]] == {"eligible": 8, "admitted": 8, "people": 4}
    assert set(used.id) < set(all_training.id)
    for task in run.a5.TASKS:
        _, held = run.full.person_folds(ledger.loc[ledger.split.eq("train") & ledger.task.eq(task)], 3)[0]
        assert set(used.loc[used.task.eq(task), "subject"]).isdisjoint(held.subject)
    assert used.iloc[donors].split.eq("train").all()
    order = run.exposure_order(used, cfg["training"], 12)
    np.testing.assert_array_equal(order, run.exposure_order(used, cfg["training"], 24)[:12])
    invalid = ledger.copy()
    invalid.loc[2, "donor"] = 12
    with pytest.raises(ValueError, match="training donor"):
        run.training_events(invalid, False, 0)


def test_masked_loss_uses_current_ids_and_optional_source():
    reader = TypedSpanReader([9] * 4, 8, 8, [[-2, 12]] * 4).eval()
    generator = torch.Generator().manual_seed(168)
    xy = torch.rand(2, 2, 4, 2, generator=generator)
    source, target = [[torch.rand(2, 4, 15, 8, generator=generator) for _ in range(2)] for _ in range(2)]
    hidden = torch.zeros(2, 4, 15, dtype=torch.bool)
    hidden[..., 3:6] = True
    labels = torch.randint(9, (2, 2, 4, 15), generator=generator)

    def loss(source, labels, paired):
        bits, accuracy = run.masked_objective(
            reader, source, target, xy, hidden, 0, labels, paired=paired, source_xy=None,
        )
        assert bits.shape == accuracy.shape == (2,)
        return bits

    with torch.no_grad():
        changed = [stream + 10 for stream in source]
        torch.testing.assert_close(loss(source, labels, False), loss(changed, labels, False))
        assert not torch.allclose(loss(source, labels, True), loss(changed, labels, True))
        visible_labels = torch.where(hidden[:, None], labels, (labels + 1) % 9)
        torch.testing.assert_close(loss(source, labels, True), loss(source, visible_labels, True))
        assert not torch.allclose(loss(source, labels, True), loss(source, (labels + 1) % 9, True))
