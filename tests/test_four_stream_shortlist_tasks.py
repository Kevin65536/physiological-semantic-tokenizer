"""Exercise the hard-assignment-to-ordered-task handoff on synthetic IDs."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


SCRIPTS = Path(__file__).resolve().parents[1] / "experiments/scripts"
sys.path.insert(0, str(SCRIPTS))
import evaluate_four_stream_shortlist_tasks as shortlist
sys.path.remove(str(SCRIPTS))


@pytest.fixture
def tokens():
    rng = np.random.default_rng(17)
    events = np.array([f"event_{i}" for i in range(5)])
    original = rng.integers(0, 10, size=(len(events), 4, 4, 15), dtype=np.uint16)
    changed = original.copy()
    changed[:, 0] = (changed[:, 0] + 1) % 10
    return events, original, {"zero": original.copy(), **{name: changed.copy() for name in shortlist.ARMS[1:]}}


@pytest.mark.parametrize("malformed", (None, "dtype", "order", "non_s", "zero", "vocabulary"))
def test_candidate_ids_preserve_exact_public_grid(tmp_path, tokens, malformed):
    events, original, arms = tokens
    stored_events = events.copy()
    if malformed == "dtype":
        arms[shortlist.ARMS[1]] = arms[shortlist.ARMS[1]].astype(np.int64)
    if malformed == "order":
        stored_events = stored_events[::-1]
    if malformed == "non_s":
        arms[shortlist.ARMS[1]][0, 1, 0, 0] += 1
    if malformed == "zero":
        arms["zero"][0, 0, 0, 0] += 1
    if malformed == "vocabulary":
        arms[shortlist.ARMS[1]][0, 0, 0, 0] = 9000
    payload = tmp_path / "tokens.npz"
    np.savez(payload, events=stored_events, **arms)
    if malformed is None:
        ids = shortlist.read_candidate_ids(payload, events, original)
        for arm in shortlist.ARMS:
            np.testing.assert_array_equal(ids[arm], arms[arm])
    else:
        with pytest.raises((ValueError, AssertionError)):
            shortlist.read_candidate_ids(payload, events, original)


def test_direct_and_reader_lookup_receive_actual_integer_changes(tokens):
    _, original, changed = tokens
    books = [[torch.arange(40, dtype=torch.float32).reshape(10, 4) for _ in range(2)] for _ in range(2)]
    sites = torch.zeros(len(original), 2, 4, 2)

    class CaptureReader:
        def encode_target(self, source, target, xy, hidden, modality, visible, mode, source_hidden):
            assert not hidden.any() and not source_hidden.any()
            return [value + 1 for value in target]

    on = shortlist.reader_views(changed[shortlist.ARMS[1]], books, sites, {"reader": (CaptureReader(), True)})
    off = shortlist.reader_views(original, books, sites, {"reader": (CaptureReader(), True)})
    np.testing.assert_array_equal(on["reader"], on["id"] + 1)
    for output in on:
        np.testing.assert_array_equal(on[output][:, 1:], off[output][:, 1:])
        assert np.any(on[output][:, 0] != off[output][:, 0])


def test_negative_training_decision_skips_all_development_io(monkeypatch, tmp_path):
    identity = {"panel": "synthetic"}
    task = dict(status="completed", role="train", identity=identity)
    decision = dict(status="completed", gate_pass=False, selected_weight=None, identity=identity,
                    tasks={name: task for name in shortlist.adjudicate.TASK_LABELS},
                    candidates=[dict(weight=.15, passed=False, worst_seed_ma_gain=.01)])
    training = tmp_path / "training"
    training.mkdir()
    (training / "summary.json").write_text(json.dumps(decision))
    monkeypatch.setattr(shortlist, "checked_contract", lambda _: ({"experiment_id": "test"}, None, tmp_path))

    def no_data(*args):
        pytest.fail("a negative training decision must skip the development panel")

    monkeypatch.setattr(shortlist.ordered, "load_panel", no_data)
    config = tmp_path / "config"
    config.write_text("synthetic\n")
    assert shortlist.run(config) == 0
    result = json.loads((tmp_path / "downstream/summary.json").read_text())
    assert result["status"] == "not_run"
    partial = dict(decision, status="running")
    with pytest.raises(ValueError, match="expected a completed training-person"):
        shortlist.admitted(partial)


def test_token_identity_matches_training_gate_and_tokenizer(tokens, tmp_path):
    events, _, arms = tokens
    output = tmp_path / "tokens.npz"
    np.savez(output, events=events, **arms)
    digest = shortlist.file_sha256(output)
    gate = dict(selected_weight=.15)
    record = dict(status="completed", task="wg", events=len(events), panel="frozen_parent",
                  tokens_sha256=digest, selected_weight=.15, training_gate_sha256="123")
    assert shortlist.token_identity(record, tmp_path, "wg", "frozen_parent", len(events), gate, "123") == digest
    with pytest.raises(ValueError, match="does not match the admitted gate"):
        shortlist.token_identity(record, tmp_path, "wg", "frozen_parent", len(events), gate, "different")
