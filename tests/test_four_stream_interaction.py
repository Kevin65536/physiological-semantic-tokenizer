from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import evaluate_four_stream_interaction as run


def test_rank_one_interaction_recovers_synthetic_product_with_additive_controls():
    rng = np.random.default_rng(772)
    z = rng.normal(size=(2400, 2))
    eeg, hb = z.T
    score = np.column_stack((eeg + hb + rng.normal(scale=0.4, size=len(z)), eeg, hb))
    truth = np.where(0.35 * eeg + 0.3 * hb + 2.5 * eeg * hb + rng.normal(scale=0.2, size=len(z)) > 0, 1.0, -1.0)
    train = slice(0, 1600)
    dev = slice(1600, None)
    predictions, terms = run.calibrate(score[train], score[dev], truth[train], np.full(1600, 1 / 1600), 0.1)
    ba = {name: (np.sign(values) == truth[dev]).mean() for name, values in predictions.items()}
    assert ba["interaction"] > max(ba["stack_additive"], ba["nonlinear_eeg"], ba["nonlinear_hb"]) + 0.15
    assert isinstance(terms["interaction"], float)


def test_outer_members_cannot_select_or_calibrate_their_logits():
    rng = np.random.default_rng(204)
    rows = []
    for subject in range(9):
        for event in range(6):
            rows.append(dict(task="wg", dataset="fixture", subject=f"P{subject}", record="one", event=event,
                             id=f"{subject}_{event}", condition=("BL", "WG")[event % 2], split="train"))
    meta = pd.DataFrame(rows)
    x = rng.normal(size=(len(meta), 4, 4, 15, 3)).astype(np.float32)
    tune = yaml.safe_load(run.CONFIG.read_text())["readout"]
    forecasts, choices, coefficients, folds = run.fit_outer(meta, x, "fixture", True, tune)
    outer_zero = set(folds[(folds.outer_fold == 0) & (folds.held_stage == "outer")].subject)
    nested = folds[(folds.outer_fold == 0) & (folds.held_stage != "outer")]
    assert set(nested.subject).isdisjoint(outer_zero)
    for _, rows in nested.groupby("inner_fold"):
        assert set(rows[rows.held_stage == "inner"].subject).isdisjoint(rows[rows.held_stage == "calibration_tune"].subject)
    touched = meta.subject.isin(outer_zero)
    meta.loc[touched, "condition"] = meta.loc[touched, "condition"].map({"BL": "WG", "WG": "BL"})
    newer, next_choices, next_coefficients, _ = run.fit_outer(meta, x, "fixture", True, tune)
    refs = ["method", "id", "prediction", "signed_margin"]
    pd.testing.assert_frame_equal(forecasts[forecasts.outer_fold == 0][refs], newer[newer.outer_fold == 0][refs])
    pd.testing.assert_frame_equal(choices[choices.outer_fold == 0], next_choices[next_choices.outer_fold == 0])
    assert [p for p in coefficients if p["outer_fold"] == 0] == [p for p in next_coefficients if p["outer_fold"] == 0]


def test_train_only_loader_never_materializes_nontrain_features(tmp_path):
    ledger = tmp_path / "events.csv"
    ledger.write_text("id,event,status,split\nT1,0,complete,train\nD1,ignore,held,validation\nT2,1,complete,train\n")
    meta, selected = run.training_roster(ledger)
    assert set(meta.id) == {"T1", "T2"}
    expected = np.ones((3, 4, 4, 15, 2), dtype=np.float32)
    expected[1] = np.nan
    arr = tmp_path / "full__fixture.npy"
    np.save(arr, expected)
    train, digest = run.load_train_rows(arr, selected, {"arrays": {arr.stem: list(expected.shape)}})
    np.testing.assert_array_equal(train, expected[[0, 2]])
    assert len(digest) == 64


def test_gate_includes_pure_additive_and_same_procedure_raw_comparators():
    contract = yaml.safe_load(run.CONFIG.read_text())
    run.check(contract)
    gates = run.plans_for_gate(contract)
    assert len(gates) == 4
    for _, _, refs in gates:
        assert len(refs) == len(set(refs)) == 30
        assert ("outer_oof", "raw__interaction", 0) in refs
        assert any("no_cross" in label and label.endswith("__stack_additive") for _, label, _ in refs)
