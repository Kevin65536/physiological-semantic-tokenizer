"""Contracts and hard-forward synthetic checks for the fifth-round EEG adaptation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "scripts"))
import score_four_stream_eeg_hard_attributes as score
import train_four_stream_eeg_hard_attributes as train


def test_contract_rejects_protected_scope(tmp_path):
    c, _ = train.config(train.CONFIG)
    c["scope"]["splits"] += ["test"]
    wrong = tmp_path / "wrong.yaml"
    wrong.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError, match="traversal contract"):
        train.config(wrong)


def test_hard_forward_updates_only_encoder_tail(capsys):
    train.synthetic()
    proof = capsys.readouterr().out
    assert '"integer_lookup_exact": true' in proof
    assert '"evaluation_voltage_exact": true' in proof
    assert '"frozen_weights_exact": true' in proof
    assert '"measured_alters_encoder_gradient": true' in proof


def test_code_support_respects_people_and_counts():
    events = pd.DataFrame({"subject": ["a", "b", "c", "d"], "split": ["train"] * 3 + ["validation"]})
    ids = np.zeros((4, 4, 4, 15), dtype=np.int64)
    ids[0, :, :, 1] = 1
    ids[3, :, :, :3] = 1
    result = score.health(ids, events, [4] * 4, {"min_train_patches": 3, "min_train_people": 3})
    assert len(result) == 8
    np.testing.assert_allclose(result.loc[result.split.eq("validation"), "supported_coverage"], 0.8)
