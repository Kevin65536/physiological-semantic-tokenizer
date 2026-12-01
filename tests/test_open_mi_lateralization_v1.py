from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/scripts"))
import open_mi_lateralization_v1 as assay


def test_native_homologous_sign_is_invariant_to_swapping_intended_hand_and_mirror():
    mu = np.array([-1., -4.])
    hb = np.array([[.2, .5], [.9, -.3]])
    left, optical_left = assay.signed_lateralization(mu, hb, "LMI")
    assert left == 3
    np.testing.assert_allclose(optical_left, [.7, .8])
    right, optical_right = assay.signed_lateralization(mu[::-1], hb[::-1], "RMI")
    assert right == left
    np.testing.assert_array_equal(optical_left, optical_right)
    wrong, optical_wrong = assay.signed_lateralization(mu, hb, "RMI")
    assert wrong == -left
    np.testing.assert_array_equal(optical_wrong, -optical_left)


def test_original_ordinal_pairs_remain_fixed_across_quality_exclusions():
    rows = pd.DataFrame(dict(subject="subject_004", record="session_00", split="train", event=np.arange(20),
                             id=[f"x{i}" for i in range(20)], condition=["LMI", "RMI"] * 10))
    rows["status"] = "complete"
    rows.loc[1, "status"] = "upstream quality exclusion"
    paired = assay.original_blocks(rows)
    assert len(paired) == 20 and paired.pair_id.nunique() == 10 and paired.valid_original_block.all()
    assert paired.loc[0, "pair_id"] == paired.loc[1, "pair_id"]
    assert paired.loc[0, "pair_id"] != paired.loc[2, "pair_id"]


def test_nonoverlapping_clock_intervals_use_ceil_and_mu_band():
    cfg = assay.config()
    assert cfg["timing"]["cue_s"][-1] <= cfg["timing"]["early_eeg_s"][0]
    assert cfg["timing"]["early_eeg_s"][-1] == cfg["timing"]["late_hb_s"][0]
    t = np.arange(800) / 200
    freqs = np.sin(t[:, None] * 2 * np.pi * np.array([10, 20]))
    p = assay.power_db(freqs)
    assert p[0] - p[1] > 50
    a = assay.relative_segment(np.arange(20), 10, 0.211, [0, 0.3])
    np.testing.assert_array_equal(a, [3, 4, 5])
