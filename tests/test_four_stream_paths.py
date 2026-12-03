import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "scripts"))
from evaluate_four_stream_paths import TASKS, capture, paste, planted_delays, probability, readout_people
from src.foundation.typed_span import TypedSpanReader


def test_nonwrapping_paste_retains_original_support_and_boundaries():
    x = torch.randn(4, 15, 40)
    donor = torch.randn(4, 4, 40)
    out = paste(x, donor, 6, 1)
    assert torch.equal(out[:, :6], x[:, :6])
    assert torch.equal(out[:, 10:], x[:, 10:])
    seq = out[:, 6:10].reshape(4, 80, 2)
    torch.testing.assert_close(seq[:, 0], x[:, 6, :2])
    torch.testing.assert_close(seq[:, -1], x[:, 9, -2:])
    torch.testing.assert_close(seq[:, 5:-5], donor.reshape(4, 80, 2)[:, 5:-5])


def test_captured_messages_reproduce_same_path_reader():
    reader = TypedSpanReader([5, 5, 5, 5], 4, 8, [(-4, 8)] * 4).eval()
    source = [torch.randn(2, 4, 15, 4) for _ in range(2)]
    target = [torch.randn(2, 4, 15, 4) for _ in range(2)]
    xy = torch.randn(2, 2, 4, 2)
    mask = torch.zeros(2, 4, 15, dtype=torch.bool)
    mask[:, :, 6:10] = True
    for mod in (0, 1):
        out, q, message, _ = capture(reader, source, target, xy, mask, mod, True)
        for j in range(2):
            ports = (j, j+2) if mod else (2*j, 2*j+1)
            torch.testing.assert_close(out[j], reader.norm(q[j] + sum(message[p] for p in ports)))
        logits = reader.output[2*mod](out[0][mask])
        scores = probability(logits, torch.zeros(len(logits), dtype=torch.long))
        assert np.isfinite(scores[1].detach().numpy()).all()
        assert torch.all((scores[4] >= 0) & (scores[4] <= 2))


def test_positive_control_finds_known_delay_in_both_directions():
    rows = planted_delays()
    correct = rows[rows.control == "true"]
    assert set(correct.planted_seconds) == {0, 4, 8}
    assert correct.planted_seconds.eq(correct.peak_seconds).all()
    assert rows[rows.control == "wrong"].nll_bits.min() > correct.nll_bits.max() + 2


def test_incomplete_classes_have_no_paired_balanced_accuracy():
    task = "mental_arithmetic"
    a, b = TASKS[task]
    rows = pd.DataFrame(dict(task=task, target=1, control="donor",
                             subject=["complete", "complete", "missing", "empty"]))
    pred = rows.iloc[:3].assign(path=0, condition=[a, b, a],
                                 true_prediction=[a, b, a], changed_prediction=[b, b, a])
    result = readout_people(pred, rows)
    first = result[result.path.eq(0)].set_index("subject")
    assert first.loc["complete", "true_balanced_accuracy"] == 1.0
    assert first.loc["complete", "changed_balanced_accuracy"] == 0.5
    assert first.loc["missing", "status"] == "missing_class"
    assert pd.isna(first.loc["missing", "changed_macro_f1"])
    assert first.loc["empty", "status"] == "no_paired_events"
