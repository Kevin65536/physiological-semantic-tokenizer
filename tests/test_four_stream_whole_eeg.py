"""Check whole-EEG isolation, near donor identity and the non-pairing state null."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
from score_four_stream_whole_eeg import measurements, near_pairs, synthetic, validate


def test_target_eeg_affects_only_scoring_labels():
    validate()
    rng = torch.Generator().manual_seed(7)
    eeg = torch.randn((3, 4, 15, 400), generator=rng)
    hb = torch.randn((3, 4, 15, 40), generator=rng)
    scales = torch.ones((3, 2, 4))
    source, before = measurements(eeg, hb, scales, 1)
    after_source, after = measurements(2 * eeg, hb, scales, 1)
    np.testing.assert_array_equal(source, after_source)
    np.testing.assert_allclose(after - before, 20 * np.log10(2), atol=4e-6)


def test_donors_preserve_groups_and_both_clocks():
    roster = pd.DataFrame(
        dict(dataset="simultaneous", task="wg", split="train", subject="p", record="r",
             id=["a", "b", "c", "d", "e"], condition=["WG", "WG", "WG", "WG", "BL"],
             eeg_start=[0., 45., 300., 310., 33.], hb_start=[0., 41., 300., 349., 34.]),
    )
    pairs, lost = near_pairs(roster)
    assert list(pairs.id) == ["a", "b"]
    assert list(pairs.near_donor_id) == ["b", "a"]
    assert set(lost.id) == {"c", "d", "e"}


def test_model_distinguishes_trial_from_shared_person_or_condition():
    evidence = synthetic()
    assert evidence["status"] == "passed"
    by_control = {r["method"]: r for r in evidence["state_only"]}
    assert not by_control["donor_input"]["pass"]
