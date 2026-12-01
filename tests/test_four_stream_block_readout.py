from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import evaluate_four_stream_block_readout as run


def sample():
    rng = np.random.default_rng(9)
    rows = []
    for person in range(7):
        for event in range(6):
            rows.append(dict(task="mental_arithmetic", dataset="fixture", subject=f"p{person}", record="record",
                             event=event, id=f"{person}_{event}", condition=("BL", "MA")[event % 2],
                             split="train" if person < 5 else "validation"))
    x = rng.normal(size=(len(rows), 4, 4, 15, 8)).astype(np.float32)
    return pd.DataFrame(rows), x


def test_equal_weight_replays_full_ridge_and_controls_are_distinct():
    meta, x = sample()
    config = yaml.safe_load(run.CONFIG.read_text())["readout"]
    old, _ = run.capacity.fit_family(meta, x, "prior", config)
    predictions, trials = run.fit_ordered_blocks(meta, x, "block", config, controls=True)
    equal = predictions[predictions.method == "block__equal"]
    assert run.capacity.check_predictions(equal, old[0], {"score_atol": 1e-9}, "prior__full") < 1e-9
    assert set(predictions.method) == {"block__equal", "block__weighted", "block__eeg", "block__hb", "block__late"}
    assert trials.groupby("mode").size().to_dict() == {"joint": 20, "eeg": 4, "hb": 4, "late": 20}


def test_held_data_cannot_select_modality_weight_or_regularization():
    meta, x = sample()
    config = yaml.safe_load(run.CONFIG.read_text())["readout"]
    _, before = run.fit_ordered_blocks(meta, x, "block", config, controls=True)
    x[meta.split == "validation"] = 999.0
    _, after = run.fit_ordered_blocks(meta, x, "block", config, controls=True)
    pd.testing.assert_frame_equal(before, after)


def test_margins_bind_all_fair_references_before_scope_access():
    config = yaml.safe_load(run.CONFIG.read_text())
    run.check(config)
    gates = run.gate_plan(config)
    assert len(gates) == 4
    assert all(len(references) == len(set(references)) == 36 for _, _, references in gates)
    assert all(("block", "raw__weighted", 0) in references for _, _, references in gates)
    config["scope"]["splits"].append("test")
    with pytest.raises(ValueError, match="fixed public"):
        run.check(config)
