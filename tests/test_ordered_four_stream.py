"""Fixed-support training and supervision controls for the ordered task reader."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.foundation.ordered_four_stream import OrderedFourStreamTasks
from src.foundation.typed_span import TypedSpanReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import train_four_stream_ordered_tasks as train


def sample():
    codes = [[torch.randn(2, 4, 15, 6) for _ in range(2)] for _ in range(2)]
    xy = torch.randn(2, 2, 4, 2)
    initial = TypedSpanReader([8] * 4, 6, 8, [(-6, 8)] * 4)
    return codes, xy, initial


def test_no_cross_task_logits_are_independent_and_ordered():
    codes, xy, initial = sample()
    model = OrderedFourStreamTasks(initial, 2, 3, cross=False)
    logits = model(codes, xy)
    rotated = [codes[0], [x.roll(4, dims=-2) for x in codes[1]]]
    after = model(rotated, xy)
    torch.testing.assert_close(after[:, 0], logits[:, 0], rtol=0, atol=0)
    assert not torch.equal(after[:, 1], logits[:, 1])
    logits[:, 0].sum().backward()
    assert model.project[0].weight.grad is not None
    assert torch.count_nonzero(model.project[2].weight.grad) == 0
    assert all(p.grad is None for p in model.reader.parameters())


def test_cross_task_paths_change_only_opposite_target_and_keep_vocab_frozen():
    codes, xy, initial = sample()
    model = OrderedFourStreamTasks(initial, 2, 3, cross=True)
    output_before = [p.clone() for p in model.reader.output.parameters()]
    logits = model(codes, xy)
    rotated_source = [codes[0], [x.roll(4, dims=-2) for x in codes[1]]]
    after, trace = model(codes, xy, source_codes=rotated_source, inspect=True)
    assert after.shape == (2, 2, 2)
    torch.testing.assert_close(after[:, 1], logits[:, 1], rtol=0, atol=0)
    assert not torch.equal(after[:, 0], logits[:, 0])
    assert set(trace[0]) == set(trace[1]) == {0, 1, 2, 3}
    weight, message = trace[0][0]
    assert weight.shape == (2, 4, 15, 16) and message.shape == (2, 4, 15, 8)
    torch.testing.assert_close(weight.sum(-1), torch.ones_like(weight[..., 0]))
    torch.testing.assert_close(after, model(codes, xy, source_codes=rotated_source))
    optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    logits.square().mean().backward()
    assert model.reader.paths[0].key.weight.grad.abs().sum() > 0
    optimizer.step()
    for a, b in zip(output_before, model.reader.output.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_ordered_training_exposure_is_person_and_class_equal_and_paired():
    frame = pd.DataFrame({"subject": ["a"] * 4 + ["b"] * 2, "condition": [0, 0, 0, 1, 0, 1]})
    probs = train.event_probabilities(frame)
    np.testing.assert_allclose(probs, [1 / 12, 1 / 12, 1 / 12, 1 / 4, 1 / 4, 1 / 4])
    a = train.ordered_draws(frame, probs, seed=1201, epoch=16)
    b = train.ordered_draws(frame, probs, seed=1201, epoch=16)
    np.testing.assert_array_equal(a, b)


def test_source_null_replaces_only_requested_source_ids_and_geometry():
    ids = np.arange(3 * 4 * 4 * 15).reshape(3, 4, 4, 15)
    xy = torch.randn(3, 2, 4, 2)
    panel = (pd.DataFrame({"donor": [1, 0, -1]}), ids, xy, None, None)
    ix = np.array([0, 1])
    cfg = {"rotate_slots": 5, "rotate_sites": 1}
    shifted, shifted_xy, donor = train.source_batch(panel, ix, "rotate_time", cfg)
    np.testing.assert_array_equal(shifted[..., 5:], ids[ix, ..., :-5])
    np.testing.assert_array_equal(donor, ix)
    torch.testing.assert_close(shifted_xy, xy[ix])
    shifted, shifted_xy, _ = train.source_batch(panel, ix, "rotate_site", cfg)
    np.testing.assert_array_equal(shifted[:, :, 1:], ids[ix, :, :-1])
    torch.testing.assert_close(shifted_xy[:, :, 1:], xy[ix, :, :-1])
    changed, changed_xy, donor = train.source_batch(panel, ix, "mismatch", cfg)
    np.testing.assert_array_equal(donor, [1, 0])
    np.testing.assert_array_equal(changed, ids[donor])
    torch.testing.assert_close(changed_xy, xy[donor])


@pytest.mark.parametrize("seed", [1201, 1217])
def test_retained_reader_accepts_both_completion_receipt_versions(tmp_path, monkeypatch, seed):
    path = tmp_path / "previous.yaml"
    previous = dict(scope="public", parent="parent", parent_seed=17, output="previous",
                    training=dict(seed=1201, steps=1152))
    if seed == 1217:
        previous["repeat"] = dict(reader_seed=seed, steps=dict(typed=1152))
    path.write_text(yaml.safe_dump(previous))
    cfg = dict(scope="public", parent="parent", parent_seed=17, seeds={seed: path.name},
               arms={"pretrained_cross": dict(pretrained=True, cross=True)})
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(train.fixed, "CONFIG", path)
    monkeypatch.setattr(train.fixed, "make_reader", lambda arm, seed: torch.nn.Linear(2, 2))
    panel = {"parent": "fixture"}
    signature = dict(parent=json.dumps(panel, sort_keys=True), contract=train.file_sha256(path),
                     arm="typed", phase="training")
    folder = tmp_path / "previous" / "typed"
    folder.mkdir(parents=True)
    expected = torch.nn.Linear(2, 2)
    torch.save(dict(signature=signature, step=1152, reader=expected.state_dict()), folder / "checkpoint.pt")
    receipt = dict(status="completed", steps=1152, configuration=previous, checkpoint_signature=signature)
    if seed == 1217:
        receipt["reader_seed"] = seed
    (folder / "done.json").write_text(json.dumps(receipt))

    reader, info = train.init_reader(cfg, "pretrained_cross", seed, panel)
    assert info["checkpoint"] == "previous/typed/checkpoint.pt"
    for a, b in zip(reader.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
