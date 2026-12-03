from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.scripts.score_four_stream_decision_paths import (
    capture, intervention_batch, measured_attributes, paired_people, per_event_records, perturb_sources, recombine,
)
from src.foundation.four_stream_decision import adapt_paths, donor_indices
from src.foundation.ordered_four_stream import OrderedFourStreamTasks
from src.foundation.typed_span import TypedSpanReader


def fixed_model():
    reader = TypedSpanReader([12] * 4, 8, 8, [(-6, 8)] * 4)
    model = OrderedFourStreamTasks(reader, 2, 2, cross=True)
    dimensions = (2, 4, 15, 8)
    codes = [[torch.randn(dimensions) for _ in range(2)] for _ in range(2)]
    xy = torch.randn(2, 2, 4, 2)
    return model.eval(), codes, xy


def test_quiet_initialization_and_matched_extra_capacity():
    base, codes, xy = fixed_model()
    before = base(codes, xy)
    added = []
    for kind in ("conditional", "generic"):
        model = deepcopy(base)
        adapt_paths(model.reader, kind, seed=13)
        output = model(codes, xy)
        torch.testing.assert_close(output, before, rtol=0, atol=0)
        added.append(sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in base.parameters()))
        new = {name: p for name, p in model.named_parameters() if name not in dict(base.named_parameters())}
        output.square().mean().backward()
        assert any(torch.count_nonzero(p.grad) > 0 for p in new.values())
    assert added == [4 * 17] * 2


@pytest.mark.parametrize("kind", ["fixed", "conditional", "generic"])
def test_actual_forward_matches_message_replay(kind):
    model, codes, xy = fixed_model()
    adapt_paths(model.reader, kind, seed=19)
    logits, queries, messages = capture(model, codes, xy)
    torch.testing.assert_close(torch.stack([recombine(model, queries, messages, m) for m in range(2)], dim=1), logits)
    dropped = {(m, p): torch.zeros_like(x) for (m, p), x in messages.items()}
    no_cross = model(codes, xy, use_cross=False)
    for mod in range(2):
        torch.testing.assert_close(recombine(model, queries, dropped, mod), no_cross[:, mod])
    if kind != "fixed":
        with pytest.raises(NotImplementedError, match="realized forward messages"):
            model(codes, xy, inspect=True)


def test_nonwrapping_time_and_region_controls():
    ids = torch.arange(4 * 4 * 15).reshape(1, 4, 4, 15)
    for control, offset in (("early", -2), ("late", 2)):
        changed = perturb_sources(ids, control)
        torch.testing.assert_close(changed[..., :4], ids[..., :4])
        torch.testing.assert_close(changed[..., 12:], ids[..., 12:])
        torch.testing.assert_close(changed[..., 4:12], ids[..., 4 + offset:12 + offset])
    torch.testing.assert_close(perturb_sources(ids, "region")[:, :, 0], ids[:, :, 1])


def test_matched_donors_require_task_person_split_record_class_and_two_clocks():
    defaults = dict(dataset="signal", subject="1", task="ma", split="train", record="r", condition="u")
    settings = [{}, {}, {"condition": "v"}, {"subject": "other"}, {"split": "validation"}, {"record": "z"}, {}]
    coordinates = [(0, 1), (50, 51), (50, 51), (50, 51), (50, 51), (50, 51), (100, 52)]
    mapping = [1, 0, -1, -1, -1, -1, -1]
    ledger = pd.DataFrame([dict(defaults, **row, id=str(i), eeg_start=a, hb_start=b, donor=mapping[i])
                           for i, (row, (a, b)) in enumerate(zip(settings, coordinates, strict=True))])
    selected = np.array([6, 3, 0, 1, 2, 4, 5])
    donors, counts = donor_indices(ledger, selected)
    assert list(donors) == [-1, -1, 1, 0, -1, -1, -1]
    assert list(counts) == [0, 0, 1, 1, 0, 0, 0]
    assert list(donor_indices(ledger, [1])[0]) == [-1]
    changed_clock = ledger.copy()
    changed_clock.loc[1, "hb_start"] = 10
    with pytest.raises(ValueError, match="disjoint"):
        donor_indices(changed_clock, selected)
    wrong_person = ledger.copy()
    wrong_person.loc[0, "donor"] = 3
    with pytest.raises(ValueError, match="same-person"):
        donor_indices(wrong_person, selected)
    with pytest.raises(ValueError, match="forbidden"):
        donor_indices(ledger.assign(split="test"), selected)


def test_paired_people_replay_reports_intact_and_perturbed_on_same_classes():
    model, _, xy = fixed_model()
    rng = torch.Generator().manual_seed(92)
    ids = torch.randint(12, (2, 4, 4, 15), generator=rng)
    book = torch.randn(4, 12, 8, generator=rng)

    def lookup(index):
        return [[book[2 * m + b][index[:, 2 * m + b]] for b in range(2)] for m in range(2)]

    variants = intervention_batch(model, lookup(ids), xy, ids, ids.flip(0), xy.flip(0), torch.tensor([0, 1]), lookup)
    meta = pd.DataFrame(dict(id=["a", "b"], dataset="d", task="ma", subject="p", condition=["x", "y"]))
    events = pd.concat(per_event_records(meta, ["x", "y"], variants))
    coverage = pd.DataFrame(dict(dataset=["d"], task=["ma"], subject=["p"], planned_events=[3], donor_events=[2]))
    people = paired_people(events, coverage, {"ma": ["x", "y"]})
    assert people.paired_events.eq(2).all()
    assert people.loc[people.control == "true", "paired_ba_decrease"].eq(0).all()
    assert people.loc[people.path == "SO_interaction", "paired_nll_increase"].eq(0).all()
    assert people.loc[people.path == "SO_interaction", "so_interaction_margin_rms"].gt(0).any()


def test_measured_attributes_preserve_two_colors_and_inverse_gain():
    eeg_time = np.arange(400) / 200
    eeg = np.broadcast_to(np.sin(2 * np.pi * 10 * eeg_time), (1, 4, 15, 400))
    hb_time = np.arange(300) / 10
    scale = np.broadcast_to(np.arange(1, 5), (1, 2, 4)).astype(float)
    gain = np.array([0.75])
    trajectory = hb_time[:, None] * np.array([[3.0, -2.0]]) + np.array([[5.0, 8.0]])
    hb = gain[:, None, None, None] * trajectory.reshape(1, 1, 15, 40) / scale[:, 1, :, None, None]
    properties = measured_attributes(eeg, hb, scale, gain)
    assert (properties[..., 0] > 0.999).all()
    np.testing.assert_allclose(properties[0, :, 1], [3.0] * 4)
    np.testing.assert_allclose(properties[0, :, 2], [-2.0] * 4)
