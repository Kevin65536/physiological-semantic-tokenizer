from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import open_codec_transfer_v1 as transfer


def test_transfer_scope_fails_for_protected_or_unmatched_sensors():
    cfg = yaml.safe_load(transfer.CONFIG.read_text())
    transfer.validate(cfg)
    cfg["scope"]["splits"].append("test")
    with pytest.raises(ValueError, match="scope"):
        transfer.validate(cfg)
    cfg["scope"]["splits"].pop()
    cfg["transfers"]["nback"]["sites"].append("C3h")
    with pytest.raises(ValueError, match="scope"):
        transfer.validate(cfg)


def test_restoration_preserves_site_color_and_phase_with_continuous_error_floor():
    native = np.arange(2 * 2 * 15 * 40, dtype=np.float32).reshape(2, 2, 15, 40)
    scales = np.array([[1, 2], [4, 8]], dtype=np.float32)
    frozen_gain = 0.25
    stored = (native / scales[:, :, None, None]) * frozen_gain
    restored = transfer.restore_panel(stored, scales, frozen_gain, 2, 2)
    np.testing.assert_array_equal(restored.reshape(native.shape), native)
    np.testing.assert_array_equal(restored[0, 0, 1, :2], [[120, 121], [122, 123]])
    meta = pd.DataFrame({"id": ["a", "b"], "task": "nback", "split": "validation", "subject": ["a", "b"],
                         "record": "cnt_nback", "condition": "same"})
    values = restored.reshape(-1, 60, 2)
    metrics = transfer.event_metrics(meta, ["AFF3h", "AFF4h"], values, values, [1, 1], 0, "continuous")
    assert len(metrics) == 8
    assert (metrics.select_dtypes("number").to_numpy() == 0).all()


def test_assignment_chance_preserves_person_condition_site_and_phase():
    meta = pd.DataFrame({"subject": ["a", "a", "a", "b"], "condition": ["x", "x", "y", "x"]})
    left = np.array([[[0, 0]], [[1, 0]], [[1, 1]], [[0, 1]]])
    right = 1 - left
    first, second = transfer.grouped_agreement(meta, left, right, np.array([1, 0]))
    assert first == dict(subject="a", comparable_assignments=4, agreement=1, conditional_chance=.75)
    assert second["comparable_assignments"] == 0
    assert np.isnan(second["agreement"])


def test_overlap_distinguishes_source_people_records_and_prior_public_development():
    def row(name, split, record, event_id):
        return dict(id=event_id, dataset="same", task="task", subject=name, record=record, condition="condition",
                    event=0, eeg_start=0, hb_start=0, split=split)

    target = pd.DataFrame([row("a", "train", "target", "a1"), row("b", "validation", "target", "b1")])
    fit = pd.DataFrame([row("a", "train", "source", "a2")])
    dev = pd.DataFrame([row("b", "validation", "source", "b2")])
    flags = transfer.overlap(target, fit, dev, {"b1"})
    assert flags.source_fit_person.tolist() == [True, False]
    assert flags.source_development_person.tolist() == [False, True]
    assert not flags.source_fit_record.any() and not flags.source_development_record.any()
    assert flags.prior_target_screen_event.tolist() == [False, True]
    with pytest.raises(ValueError, match="record or event"):
        transfer.overlap(target, fit, dev.assign(record="target"), {"b1"})
