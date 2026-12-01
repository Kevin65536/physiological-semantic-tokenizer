"""Reverse measured EEG complementation must mask scoring slots and preserve null support."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from score_four_stream_reverse_physiology import (
    ALPHA, GAP, alternatives, eeg_features, synthetic, validate,
)


def test_hidden_eeg_changes_labels_only():
    validate()
    wave = torch.randn(3, 4, 15, 400, generator=torch.Generator().manual_seed(3))
    changed = wave.clone()
    changed[..., GAP, :] *= 4
    context, measured, reference = eeg_features(wave)
    context_other, target_other, reference_other = eeg_features(changed)
    np.testing.assert_array_equal(context_other, context)
    np.testing.assert_array_equal(reference_other, reference)
    np.testing.assert_allclose(target_other[..., ALPHA] - measured[..., ALPHA], 20 * np.log10(4), atol=5e-6)


def test_hb_controls_preserve_cyclic_history_and_exchange_the_actual_site():
    rng = np.random.default_rng(4)
    ids = rng.integers(0, 5, size=(4, 4, 15, 2))
    controls = alternatives(ids, [1, 0, 3, 2])
    for name in ["shift_minus_3", "shift_plus_3"]:
        result = controls[name]
        np.testing.assert_array_equal(np.sort(result, axis=2), np.sort(ids, axis=2))
        np.testing.assert_array_equal((result == np.roll(result, 1, axis=2)).sum(2),
                                      (ids == np.roll(ids, 1, axis=2)).sum(2))
    np.testing.assert_array_equal(controls["spatial_swap"][:, 0], ids[:, 1])
    np.testing.assert_array_equal(controls["donor_input"][0], ids[1])


def test_reverse_scorer_detects_only_planted_paired_hb():
    summary = synthetic()
    assert summary["status"] == "passed"
    assert all(row["passes"] for row in summary["positive"] if row["method"] != "paired")
    assert any(not row["passes"] for row in summary["independent_null"] if row["method"] != "paired")
